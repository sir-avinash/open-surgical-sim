"""Isaac keyboard subscription for the supported Dev tissue controls.

Poll once per control frame. Optional window focus tracking clears held input
automatically. Applications still own editor-widget/viewport input activation.
"""
from .dev_tissue import tissue_input


class TissueKeyState:
    KEYS = frozenset('qeazdxcrt')

    def __init__(self):
        self.down = set()
        self.triggered = set()
        self.released = set()
        self.active = True

    def event(self, key, event_type):
        key = key.lower()
        if not self.active or key not in self.KEYS:
            return False
        if event_type == 'press':
            if key not in self.down:
                self.triggered.add(key)
            self.down.add(key)
        elif event_type == 'repeat':
            if key not in self.down:
                return False
        elif event_type == 'release':
            self.down.discard(key)
            self.released.add(key)
        else:
            return False
        return True

    def set_active(self, active):
        active = bool(active)
        if not active:
            self.released.update(self.down)
            self.down.clear()
            self.triggered.clear()
        self.active = active

    def poll(self):
        command = tissue_input(down=self.down, triggered=self.triggered, released=self.released)
        self.triggered.clear()
        self.released.clear()
        return command


class IsaacTissueKeyboard:
    def __init__(self, *, track_window_focus=False):
        import carb.input
        import omni.appwindow
        window = omni.appwindow.get_default_app_window()
        if window is None:
            raise RuntimeError('An Isaac application window is required')
        self.keyboard = window.get_keyboard()
        if self.keyboard is None:
            raise RuntimeError('The Isaac application has no keyboard device')
        self.window = window
        self.track_window_focus = bool(track_window_focus)
        self._enabled = True
        self.state = TissueKeyState()
        self._refresh_focus()
        self.api = carb.input.acquire_input_interface()
        self.key_names = {getattr(carb.input.KeyboardInput, key.upper()):key for key in self.state.KEYS}
        self.event_names = {carb.input.KeyboardEventType.KEY_PRESS:'press',
                            carb.input.KeyboardEventType.KEY_REPEAT:'repeat',
                            carb.input.KeyboardEventType.KEY_RELEASE:'release'}
        self.closed = False
        self.subscription = self.api.subscribe_to_keyboard_events(self.keyboard, self._event)

    def _refresh_focus(self):
        self.state.set_active(self._enabled and (not self.track_window_focus or self.window.is_focused()))

    def _event(self, event, *args):
        if not self.closed:self._refresh_focus()
        key = self.key_names.get(event.input)
        kind = self.event_names.get(event.type)
        if key is None or kind is None or self.closed:
            return False
        return self.state.event(key, kind)

    def poll(self):
        if self.closed:
            raise RuntimeError('Keyboard subscription is closed')
        self._refresh_focus()
        return self.state.poll()

    def set_active(self, active):
        if self.closed:
            raise RuntimeError('Keyboard subscription is closed')
        self._enabled = bool(active)
        self._refresh_focus()

    def close(self):
        if not self.closed:
            self.api.unsubscribe_to_keyboard_events(self.keyboard, self.subscription)
            self.state.set_active(False)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

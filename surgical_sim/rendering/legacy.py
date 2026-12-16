"""Optional RGB rendering for the pinned legacy SurRoL sampler interface."""


class LegacyRenderAdapter:
    """Borrow a legacy environment and own only its lazily constructed view.

    The caller owns the Isaac application and environment. Use this adapter as
    an inner context manager so its view closes before either owner shuts down.
    Reset and step retain the environment's original four-value API.
    """

    def __init__(self, env, *, stage=None):
        self.env = env
        self.stage = stage
        self._view = None
        self._closed = False

    def __getattr__(self, name):
        return getattr(self.env, name)

    def render(self, mode='rgb_array'):
        if self._closed:
            raise RuntimeError('Render adapter is closed')
        if mode != 'rgb_array':
            raise ValueError('LegacyRenderAdapter supports only rgb_array')
        if self._view is None:
            from .factory import create_view
            self._view = create_view(self.env, self.stage)
        # Source Sampler retains all frames. Copy because camera backends may
        # reuse the same buffer on the next capture.
        return self._view.capture()['rgb'].copy()

    def close(self):
        self._closed = True
        view, self._view = self._view, None
        if view is not None:
            view.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError('Render adapter is closed')
        return self

    def __exit__(self, *exc):
        self.close()

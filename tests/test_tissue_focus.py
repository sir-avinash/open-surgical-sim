from types import SimpleNamespace
import unittest
import numpy as np
from surgical_sim.input.isaac_keyboard import IsaacTissueKeyboard,TissueKeyState


class FocusTests(unittest.TestCase):
    def keyboard(self):
        window=SimpleNamespace(focused=True)
        window.is_focused=lambda:window.focused
        keyboard=IsaacTissueKeyboard.__new__(IsaacTissueKeyboard)
        keyboard.window=window;keyboard.track_window_focus=True;keyboard._enabled=True
        keyboard.state=TissueKeyState();keyboard.closed=False
        keyboard.key_names={'Q':'q','C':'c','R':'r'}
        keyboard.event_names={'press':'press','repeat':'repeat','release':'release'}
        return keyboard,window

    def event(self, keyboard, key, kind):
        return keyboard._event(SimpleNamespace(input=key,type=kind))

    def test_focus_loss_clears_motion_and_pending_reset(self):
        keyboard,window=self.keyboard()
        for key in ('Q','C','R'):self.event(keyboard,key,'press')
        window.focused=False
        command=keyboard.poll()
        np.testing.assert_array_equal(command.action,[0,0,0,0,1])
        self.assertFalse(command.reset_needle)
        self.assertFalse(self.event(keyboard,'Q','press'))
        np.testing.assert_array_equal(keyboard.poll().action,0)
        window.focused=True
        self.assertFalse(self.event(keyboard,'Q','repeat'))
        np.testing.assert_array_equal(keyboard.poll().action,0)
        self.assertTrue(self.event(keyboard,'Q','press'))
        self.assertEqual(keyboard.poll().action[0],.1)

    def test_manual_disable_survives_focus_changes(self):
        keyboard,window=self.keyboard()
        keyboard.set_active(False)
        window.focused=False;keyboard.poll();window.focused=True;keyboard.poll()
        self.assertFalse(self.event(keyboard,'Q','press'))
        keyboard.set_active(True)
        self.assertTrue(self.event(keyboard,'Q','press'))
        self.assertEqual(keyboard.poll().action[0],.1)

    def test_focus_loss_on_event_before_poll(self):
        keyboard,window=self.keyboard()
        self.event(keyboard,'C','press');keyboard.poll()
        window.focused=False
        self.assertFalse(self.event(keyboard,'Q','press'))
        self.assertEqual(keyboard.poll().action[4],1.)
        self.assertEqual(keyboard.poll().action[4],0.)


if __name__=='__main__':unittest.main()

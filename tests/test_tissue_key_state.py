import unittest
import numpy as np
from surgical_sim.input.isaac_keyboard import TissueKeyState


class TissueKeyStateTests(unittest.TestCase):
    def test_hold_repeat_release_and_reset_edges(self):
        keys=TissueKeyState()
        keys.event('Q','press');keys.event('r','press');keys.event('c','press')
        a=keys.poll();self.assertTrue(a.reset_needle)
        np.testing.assert_array_equal(a.action,[.1,0,0,0,-.5])
        self.assertEqual(a.threshold,.03)
        keys.event('r','repeat');keys.event('q','repeat')
        a=keys.poll();self.assertFalse(a.reset_needle)
        self.assertEqual(a.action[0],.1)
        keys.event('q','release');keys.event('c','release')
        a=keys.poll();np.testing.assert_array_equal(a.action,[0,0,0,0,1])
        self.assertEqual(a.threshold,.01)
        np.testing.assert_array_equal(keys.poll().action,0)
        keys.event('r','release');keys.event('r','press')
        self.assertTrue(keys.poll().reset_needle)

    def test_deactivation_releases_gripper_and_discards_reset(self):
        keys=TissueKeyState()
        for key in 'qct':keys.event(key,'press')
        keys.set_active(False)
        self.assertFalse(keys.event('q','press'))
        a=keys.poll();self.assertFalse(a.reset_tissue)
        np.testing.assert_array_equal(a.action,[0,0,0,0,1])
        np.testing.assert_array_equal(keys.poll().action,0)
        keys.set_active(True)
        np.testing.assert_array_equal(keys.poll().action,0)
        self.assertTrue(keys.event('d','press'))
        self.assertEqual(keys.poll().action[1],.1)

    def test_unknown_keys_pass_through_and_fast_edges(self):
        keys=TissueKeyState()
        for key in ('escape','n','m','p','o'):
            self.assertFalse(keys.event(key,'press'))
        self.assertFalse(keys.event('q','unknown'))
        keys.event('c','press');keys.event('c','release')
        self.assertEqual(keys.poll().action[4],1.)
        keys.event('c','release');keys.event('c','press')
        self.assertEqual(keys.poll().action[4],-.5)


if __name__ == '__main__':unittest.main()

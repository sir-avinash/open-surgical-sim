import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.envs.dev_needle_pick import DevNeedlePick


class DevNeedlePickTests(unittest.TestCase):

    def test_yaw_recording_and_deterministic_scene_reset(self):
        env=DevNeedlePick(seed=0)
        try:
            before=env.robot.state.body_q.numpy().copy()
            action=np.array([0.,0.,0.,.01,.5]);saved=action.copy()
            target=env.robot.target.copy();env._set_action(action)
            np.testing.assert_array_equal(action,saved)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertGreater(np.linalg.norm(env.robot.target-target),1e-3)
            self.assertEqual(env.psm_1_jaw,[.5])
            self.assertEqual(env.elapsed_steps,0)
            one=env.reset(seed=0);two=env.reset(seed=1)
            for key in one:np.testing.assert_array_equal(one[key],two[key])
            self.assertEqual(env.RESET_SETTLE_STEPS,60)
            self.assertEqual(env.psm_1_matrices,[])
        finally:env.close()


if __name__=='__main__':unittest.main()

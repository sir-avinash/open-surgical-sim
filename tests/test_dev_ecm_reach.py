import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.envs.dev_ecm_reach import DevECMReach


class DevECMTests(unittest.TestCase):

    def test_auxiliary_command_is_unclipped_and_does_not_step(self):
        env=DevECMReach(seed=0)
        try:
            before=env.robot.state.joint_q.numpy().copy();action=np.array([1.1,0,0]);saved=action.copy()
            env.command_ecm(action)
            np.testing.assert_array_equal(action,saved)
            np.testing.assert_array_equal(env.robot.state.joint_q.numpy(),before)
            self.assertEqual(env.elapsed_steps,0)
            targets=env.robot.target.copy()
            with self.assertRaises(ValueError):env.command_ecm([np.nan,0,0])
            np.testing.assert_array_equal(env.robot.target,targets)
            env.reset(seed=0)
            for _ in range(50):obs,reward,done,info=env.step(env.get_oracle_action(env._get_obs()))
            self.assertTrue(done and info['is_success'])
        finally:env.close()


if __name__=='__main__':unittest.main()

import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import newton
from surgical_sim.envs.dev_gauze_retrieve import DevGauzeRetrieve


class DevGauzeTests(unittest.TestCase):

    def test_jaw_records_reset_and_invalid_action(self):
        env=DevGauzeRetrieve(seed=0)
        try:
            before=env.robot.state.body_q.numpy().copy()
            action=np.array([0.,0.,0.,.7,.5]);saved=action.copy()
            env._set_action(action)
            np.testing.assert_array_equal(action,saved)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertEqual(env.psm_1_jaw,[.5])
            self.assertAlmostEqual(env.robot.target[env.robot.coordinates['psm_tool_gripper1_joint']],-np.deg2rad(20))
            self.assertEqual(env._activated,-1)
            target=env.robot.target.copy()
            with self.assertRaises(ValueError):env.step([np.nan]*5)
            np.testing.assert_array_equal(env.robot.target,target)
            self.assertEqual(len(env.psm_1_matrices),1)
            one=env.reset(seed=1);two=env.reset(seed=1)
            for key in one:np.testing.assert_array_equal(one[key],two[key])
            self.assertEqual(env.psm_1_jaw,[])
            self.assertEqual(env.RESET_SETTLE_STEPS,60)
        finally:env.close()


if __name__=='__main__':unittest.main()

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.tasks.contracts import dev_psm_action_target
from surgical_sim.envs.needle_reach import NeedleReach


class DevActionTests(unittest.TestCase):

    def test_command_dispatch_does_not_advance_newton(self):
        env=NeedleReach(seed=0)
        try:
            poses=env.robot.state.body_q.numpy().copy();q=env.robot.state.joint_q.numpy().copy()
            elapsed=env.elapsed_steps;goal=env.goal.copy()
            result=env._set_action([.1,0,0,0,0])
            self.assertTrue(result['success'])
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),poses)
            np.testing.assert_array_equal(env.robot.state.joint_q.numpy(),q)
            np.testing.assert_array_equal(env.goal,goal)
            self.assertEqual(env.elapsed_steps,elapsed)
            self.assertGreater(np.linalg.norm(env.robot.target-q),0.)
        finally:env.close()


if __name__=='__main__':unittest.main()

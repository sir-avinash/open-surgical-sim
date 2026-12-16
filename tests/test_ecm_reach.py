import ast
import json
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import ROOT,asset_path
from surgical_sim.envs.ecm_reach import ECMReach
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.robots.ecm_camera import camera_matrices,centroid_projection




class ECMTests(unittest.TestCase):


    def test_runtime_rollout_and_reset(self):
        from surgical_sim.envs import make
        env=make('ECMReach-v0',seed=0)
        first=env._get_obs()
        self.assertTrue(env.observation_space.contains(first))
        for _ in range(50):
            obs,reward,done,info=env.step(env.get_oracle_action(env._get_obs()))
            if info['is_success']:break
        self.assertEqual(reward,0)
        self.assertFalse(done)
        np.testing.assert_allclose(env.reset(seed=0)['desired_goal'],first['desired_goal'])
        for bad in ([1,2],[0,np.nan,0]):
            with self.assertRaises(ValueError):env.step(bad)
        pose=env.robot.link_pose('ecm_tool_link')
        action=np.array([.3,-1.2,.4])
        expected=pose[:3]+env.rcm[:3,:3]@np.clip(action,-1,1)*.01
        env.step(action)
        commanded={n:env.robot.target[i] for n,i in env.robot.coordinates.items()}
        np.testing.assert_allclose(env.kinematics.forward(commanded)['ecm_end_link'][:3,3],expected,atol=1e-6)
        np.testing.assert_equal(action,[.3,-1.2,.4])
        env.elapsed_steps=49
        self.assertTrue(env.step([0,0,0])[2])
        env.close()

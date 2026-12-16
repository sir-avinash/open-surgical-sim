import json
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import ROOT
from surgical_sim.tasks.misorientation import misorientation
from surgical_sim.envs.ecm_misorient import MisOrient


class MisOrientTests(unittest.TestCase):

    def test_rollout_reset_and_action(self):
        from surgical_sim.envs import make
        env=make('MisOrient-v0',seed=0)
        expected=np.random.RandomState(0).uniform(
            [np.deg2rad(-45),np.deg2rad(-22.5),0,np.deg2rad(-45)],
            [np.deg2rad(45),np.deg2rad(33.2),.24,np.deg2rad(45)])
        np.testing.assert_array_equal(env.initial_joints,expected)
        obs=env._get_obs()
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_allclose(obs['observation'][-3:],
            Rotation.from_matrix(env._tip_matrix()[:3,:3]).as_euler('xyz'))
        for _ in range(50):
            obs,reward,done,info=env.step(env.get_oracle_action(obs))
            if info['is_success']:break
        self.assertEqual(reward,0)
        self.assertFalse(done)
        env.reset(seed=0)
        q=env.robot.measured_joints()
        env.step(np.array([[2.]]))
        for name in env.active:
            value=q[name]+(np.deg2rad(3) if name=='ecm_tool_joint' else 0)
            self.assertAlmostEqual(env.robot.target[env.robot.coordinates[name]],value,places=6)
        np.testing.assert_equal(env.compute_reward([[0],[.01],[.009999]],np.zeros(1)),[0,-1,0])
        for action in ([1,2],[np.nan]):
            with self.assertRaises(ValueError):env.step(action)
        env.elapsed_steps=49
        self.assertTrue(env.step([0])[2])
        env.close()

    def test_source_wrapper_limit_policy(self):
        from types import SimpleNamespace
        env=MisOrient.__new__(MisOrient)
        q=dict(zip(env.active,[0,0,.1,1.57]))
        calls=[]
        env.robot=SimpleNamespace(measured_joints=lambda:q,
            command=lambda values,**kwargs:calls.append((values,kwargs)))
        self.assertTrue(env._apply_action([1])['command_accepted'])
        self.assertGreater(calls[-1][0]['ecm_tool_joint'],np.pi/2)
        self.assertFalse(calls[-1][1]['check_limits'])
        q['ecm_yaw_joint']=2
        self.assertFalse(env._apply_action([1])['command_accepted'])
        self.assertEqual(len(calls),1)

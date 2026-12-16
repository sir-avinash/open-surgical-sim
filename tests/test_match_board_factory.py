import unittest
import numpy as np
from surgical_sim.envs import make,register_gymnasium
from surgical_sim.backends.warp_manifold_motor import WarpManifoldMotor


class MatchBoardFactoryTests(unittest.TestCase):
    def test_gym_reset_contact_ownership_and_source_horizon(self):
        import gymnasium as gym
        with self.assertRaisesRegex(NotImplementedError,'allow_experimental=True'):
            make('MatchBoardRL-v0',seed=17)
        register_gymnasium()
        env=gym.make('surgical_sim/MatchBoardRL-v0',allow_experimental=True,seed=17)
        try:
            legacy=env.unwrapped.legacy
            self.assertTrue(legacy.runtime_spec.experimental)
            self.assertEqual(legacy.distance_threshold,.025)
            obs,info=env.reset(seed=17)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(env.action_space.shape,(5,))
            self.assertEqual(legacy.distance_threshold,.02)
            motor=legacy.robot.motor_controller
            self.assertIsInstance(motor,WarpManifoldMotor)
            self.assertEqual(motor.force_mode,'persistent')
            self.assertTrue(motor.witness_force_points and motor.spinning_friction)
            # A synthetic attachment tests cleanup, not physical grasp success.
            legacy.attachment.update(legacy.initial_waypoint_height+.05,[False,False])
            weld=legacy.attachment.attachment;old_robot=legacy.robot
            self.assertIsNotNone(weld)
            again,_=env.reset(seed=17)
            self.assertFalse(weld.active);self.assertEqual(old_robot.force_controllers,[])
            self.assertIsNot(legacy.robot.motor_controller,motor)
            self.assertIsNot(legacy.robot.motor_controller.manifolds,motor.manifolds)
            for key in obs:np.testing.assert_array_equal(obs[key],again[key])
            # Exercise the boundary without presenting it as a full rollout.
            legacy.elapsed_steps=99;env._elapsed_steps=99
            result=env.step(np.zeros(5,dtype=np.float32))
            observation,reward,terminated,truncated,info=result
            self.assertFalse(terminated);self.assertTrue(truncated)
            self.assertTrue(info['TimeLimit.truncated'])
            self.assertTrue(env.observation_space.contains(observation))
            self.assertEqual(reward,legacy.compute_reward(observation['achieved_goal'],observation['desired_goal']))
        finally:env.close()
        self.assertIsNone(legacy.robot)


if __name__=='__main__':unittest.main()

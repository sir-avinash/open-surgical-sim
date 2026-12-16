import unittest
import numpy as np
from surgical_sim.envs import make, register_gymnasium


class PegBoardFactoryTests(unittest.TestCase):
    def test_gym_spaces_reset_cleanup_and_horizon(self):
        import gymnasium as gym
        with self.assertRaisesRegex(NotImplementedError, 'allow_experimental=True'):
            make('BiPegBoardRL-v0', seed=0)
        register_gymnasium()
        env = gym.make('surgical_sim/BiPegBoardRL-v0', allow_experimental=True, seed=0)
        try:
            legacy = env.unwrapped.legacy
            self.assertTrue(legacy.runtime_spec.experimental)
            self.assertEqual(legacy.runtime_spec.source, 'dev')
            self.assertEqual(legacy.distance_threshold, .025)
            self.assertEqual(env.action_space.shape, (10,))
            obs, _ = env.reset(seed=0)
            self.assertTrue(env.observation_space.contains(obs))
            action, index = legacy.get_oracle_action(obs)
            self.assertEqual(action.shape, (10,))
            self.assertEqual(index, 0)
            # Force only the lifecycle inputs, not a claim of physical grasp.
            legacy.attachment.command(1, -1, [[8], [8]])
            legacy.attachment.update(legacy.goal[2] + .051, legacy.goal[2], [[8], [8]])
            weld = legacy.attachment.live[legacy.attachment.constraint_id]
            old_robot = legacy.robot
            again, _ = env.reset(seed=0)
            self.assertFalse(weld.active)
            self.assertEqual(old_robot.force_controllers, [])
            for key in obs:
                np.testing.assert_array_equal(again[key], obs[key])
            legacy.elapsed_steps = 99
            env._elapsed_steps = 99
            observation, reward, terminated, truncated, info = env.step(np.zeros(10, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertTrue(info['TimeLimit.truncated'])
            self.assertTrue(env.observation_space.contains(observation))
            self.assertEqual(reward, legacy.compute_reward(observation['achieved_goal'], observation['desired_goal']))
        finally:
            env.close()
        self.assertIsNone(legacy.robot)


if __name__ == '__main__':
    unittest.main()

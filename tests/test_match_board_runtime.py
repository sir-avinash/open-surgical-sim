import unittest
import numpy as np
from surgical_sim.envs.match_board import MatchBoard


class MatchBoardRuntimeTests(unittest.TestCase):
    def test_reset_cleans_attachments_and_step_preserves_source_interface(self):
        env=MatchBoard(seed=17)
        try:
            self.assertEqual(env.distance_threshold,.025)
            old_robot=env.robot
            # Synthetic lifecycle setup tests cleanup, not a physical grasp.
            env.attachment.update(env.initial_waypoint_height+.05,[False,False])
            weld=env.attachment.attachment
            self.assertIsNotNone(weld)
            obs=env.reset(seed=17)
            self.assertFalse(weld.active)
            self.assertEqual(old_robot.force_controllers,[])
            self.assertEqual(env.distance_threshold,.02)
            self.assertEqual(env.attachment.activated,-1)
            self.assertIsNone(env.attachment.attachment)
            self.assertTrue(env.observation_space.contains(obs))
            before=env.robot.state.body_q.numpy().copy()
            with self.assertRaises(ValueError):env.step([0,0,float('nan'),0,0])
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            # Check the boundary without pretending this is a 100-action rollout.
            env.elapsed_steps=99
            obs,reward,done,info=env.step(np.zeros((5,1)))
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(done);self.assertTrue(info['TimeLimit.truncated'])
            self.assertEqual(reward,env.compute_reward(obs['achieved_goal'],obs['desired_goal']))
        finally:env.close()
        self.assertIsNone(env.robot)


if __name__=='__main__':unittest.main()

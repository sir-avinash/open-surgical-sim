import unittest
import numpy as np
from surgical_sim.envs.pick_and_place import PickAndPlace


class PickAndPlaceRuntimeTests(unittest.TestCase):
    def test_dual_attachments_release_and_reset_cleanup(self):
        env=PickAndPlace(seed=0)
        try:
            self.assertEqual(env.RESET_SETTLE_STEPS,0)
            poses=env.robot.state.body_q.numpy().copy()
            _,points,_=env._object_state()
            env.attachments.update(points[:,2],[True,True],-.5,approximate=True)
            self.assertEqual(len(env.robot.force_controllers),2)
            self.assertEqual(env.attachments.slots,[1,2])
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),poses)
            old=list(env.attachments.history)
            env._set_action([0,0,0,0,.5])
            self.assertEqual(env.attachments.slots,[None,None])
            self.assertEqual(env.robot.force_controllers,[])
            self.assertTrue(all(not a.active for a in old))
            env.attachments.update(points[:,2],[True,True],-.5,approximate=True)
            old=list(env.attachments.history);model=env.robot.model
            obs=env.reset(seed=0)
            self.assertEqual(env.RESET_SETTLE_STEPS,60)
            self.assertIsNot(env.robot.model,model)
            self.assertTrue(all(not a.active for a in old))
            self.assertEqual(env.attachments.next_id,1)
            self.assertEqual(env.robot.force_controllers,[])
            self.assertTrue(env.observation_space.contains(obs))
            obs,reward,done,info=env.step(np.zeros((5,1)))
            self.assertEqual(env.elapsed_steps,1)
            self.assertFalse(done)
            self.assertEqual(reward,env.compute_reward(obs['achieved_goal'],obs['desired_goal']))
            self.assertTrue(np.isfinite(obs['observation']).all())
            with self.assertRaises(ValueError):env.step([0,0,0,0,np.nan])
        finally:env.close()


if __name__=='__main__':unittest.main()

from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
from surgical_sim.envs.needle_rings import NeedleRings,NeedleRingsAttachment


class NeedleRingsRuntimeTests(unittest.TestCase):

    def test_reset_spaces_budget_and_cleanup(self):
        env=NeedleRings(seed=0,max_episode_steps=2)
        try:
            self.assertTrue(env.robot.motor_controller.spinning_friction)
            initial=env._get_obs()
            self.assertTrue(env.observation_space.contains(initial))
            self.assertEqual(len(env._waypoints),6)
            self.assertEqual(env.compute_reward(env.goal,env.goal),0.)
            self.assertEqual(env.compute_reward(env.goal+[1,0,0],env.goal),-1.)
            for invalid in (np.zeros(9),np.full(10,np.nan)):
                with self.assertRaises(ValueError):env.step(invalid)
            with patch.object(env.robot,'step') as physics:
                env.elapsed_steps=1
                _,_,done,info=env.step(env.get_oracle_action(initial))
                self.assertTrue(done);self.assertEqual(physics.call_count,48)
                self.assertEqual(info['horizon_source'],'port rollout budget')
            restored=env.reset(seed=0)
            for name in initial:np.testing.assert_array_equal(initial[name],restored[name])
            self.assertEqual(env.attachment.live,{})
        finally:env.close()
        self.assertIsNone(env.robot)


if __name__=='__main__':unittest.main()

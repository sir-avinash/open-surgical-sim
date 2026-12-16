import json
from pathlib import Path
import unittest
import numpy as np
import newton
from scipy.spatial.transform import Rotation
from surgical_sim.backends.bounded_weld import BoundedWeld
from surgical_sim.backends.coupled_motor import CoupledContactMotor


class CoupledAttachmentTests(unittest.TestCase):
    def test_unsupported_constraints_are_rejected(self):
        from surgical_sim.envs.needle_pick import NeedlePick
        env=NeedlePick(seed=0)
        try:
            motor=CoupledContactMotor(env.robot)
            env.robot.solver.mj_data.eq_active[env._weld]=True
            with self.assertRaises(RuntimeError):motor.apply(1/240)
            env.robot.solver.mj_data.eq_active[env._weld]=False
            env.robot.force_controllers.append(object())
            with self.assertRaises(TypeError):motor.apply(1/240)
        finally:env.close()


    def test_task_attachment_is_coupled_once_and_released(self):
        from unittest.mock import patch
        from surgical_sim.envs.needle_pick import NeedlePick
        env=NeedlePick(seed=0,attachment='bounded')
        try:
            CoupledContactMotor(env.robot);obs=env._get_obs()
            for _ in range(50):
                obs,_,done,info=env.step(env.get_oracle_action(obs))
                if info['is_success'] or done:break
            self.assertTrue(info['is_success'])
            self.assertEqual([e['event'] for e in env.grasp_events],['contact_activation','stabilize_after_lift'])
            self.assertGreater(env.grasp_events[1]['height'],env._waypoint_z_init+.005*env.SCALING)
            self.assertEqual(len(env.attachments),1)
            weld=env.attachments[0]
            self.assertTrue(np.all(weld.peak_force<=20.))
            self.assertFalse(env.robot.solver.mj_data.eq_active[env._weld])
            with patch.object(weld,'apply',side_effect=AssertionError('Separate solve was invoked')):
                with patch.object(weld,'apply_row_force',wraps=weld.apply_row_force) as applied:
                    env.robot.step()
                    self.assertEqual(applied.call_count,1)
            env._before_step(np.array([0.,0.,0.,0.,.5]))
            self.assertIsNone(env._contact_constraint)
            self.assertFalse(weld.active)
            self.assertNotIn(weld,env.robot.force_controllers)
            env.robot.step()
            np.testing.assert_array_equal(weld.last_force,0.)
            np.testing.assert_array_equal(weld.last_wrenches,0.)
        finally:env.close()

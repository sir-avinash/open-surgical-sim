import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.envs.needle_pick import NeedlePick
from surgical_sim.backends.coupled_motor import CoupledContactMotor


class CoupledMotorTests(unittest.TestCase):
    def test_contact_only_oracle_physically_lifts_needle(self):
        env=NeedlePick(seed=0,attachment='none')
        try:
            motor=CoupledContactMotor(env.robot)
            obs=env._get_obs();success=False;saw_contacts=False
            for _ in range(50):
                obs,_,done,info=env.step(env.get_oracle_action(obs))
                saw_contacts |= all(env.jaw_contacts())
                self.assertIsNone(env._contact_constraint)
                self.assertEqual(env.attachments,[])
                self.assertFalse(env.robot.solver.mj_data.eq_active[env._weld])
                if info['is_success']:
                    success=True
                    self.assertTrue(all(env.jaw_contacts()))
                    self.assertGreater(env._waypoint_pose()[2],env._waypoint_z_init+.005*env.SCALING)
                    break
                if done:break
            self.assertTrue(success)
            self.assertTrue(saw_contacts)
            self.assertEqual(motor.physics_substeps,1)
        finally:env.close()


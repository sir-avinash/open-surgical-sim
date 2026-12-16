"""Contact/lift regression for the explicitly experimental NeedlePick path."""
import unittest
import numpy as np
from surgical_sim.envs.needle_pick import NeedlePick
from surgical_sim.backends.source_motor import SourceResponseMotor

class NeedlePickTests(unittest.TestCase):
    def test_contact_only_mode_never_adds_attachment(self):
        env=NeedlePick(seed=0,attachment='none')
        try:
            SourceResponseMotor(env.robot)
            obs=env._get_obs();saw_contacts=False;saw_lift=False
            for _ in range(50):
                obs,_,done,_=env.step(env.get_oracle_action(obs))
                saw_contacts |= all(env.jaw_contacts())
                saw_lift |= env._waypoint_pose()[2]>env._waypoint_z_init+.005*env.SCALING
                self.assertIsNone(env._contact_constraint)
                self.assertEqual(env.attachments,[])
                self.assertEqual(env.robot.force_controllers,[])
                self.assertFalse(env.robot.solver.mj_data.eq_active[env._weld])
                if done:break
            # Exercise the actual activation/lift gate, not just an empty scene.
            self.assertTrue(saw_contacts)
            self.assertTrue(saw_lift)
            self.assertNotIn('stabilize_after_lift',[e['event'] for e in env.grasp_events])
        finally:env.close()

    def test_physical_lift_precedes_stabilization(self):
        env=NeedlePick(seed=0);motor=SourceResponseMotor(env.robot)
        initial_z=env._waypoint_z_init
        obs=env._get_obs();both_before_lift=False;saw_free_lift=False
        for _ in range(50):
            was_free=env._contact_constraint is None
            obs,_,done,info=env.step(env.get_oracle_action(obs))
            if all(env.jaw_contacts()) and env._contact_constraint is None:both_before_lift=True
            if was_free and env._waypoint_pose()[2]>initial_z+.005*env.SCALING:
                saw_free_lift=True
            if info['is_success'] or done:break
        self.assertTrue(info['is_success'])
        self.assertTrue(both_before_lift)
        self.assertTrue(saw_free_lift)
        self.assertEqual([e['event'] for e in env.grasp_events],['contact_activation','stabilize_after_lift'])
        self.assertGreater(env.grasp_events[1]['height'],initial_z+.005*env.SCALING)
        for _,d,_,_,limit in motor.mapping:self.assertLessEqual(motor.peak_force[d],limit)
        self.assertEqual(len(env.attachments),1)
        attachment=env.attachments[0]
        self.assertTrue(attachment.active)
        self.assertIn(attachment,env.robot.force_controllers)
        self.assertTrue(np.all(attachment.peak_force<=20.))
        self.assertFalse(env.robot.solver.mj_data.eq_active[env._weld])
        # Opening must remove the stabilization constraint before advancing.
        env._before_step(np.array([0.,0.,0.,0.,.5]))
        self.assertIsNone(env._contact_constraint)
        self.assertFalse(attachment.active)
        self.assertNotIn(attachment,env.robot.force_controllers)
        self.assertFalse(env.robot.solver.mj_data.eq_active[env._weld])
        env.close()

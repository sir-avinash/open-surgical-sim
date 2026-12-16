"""Exercise mixed PSM/ECM motor mapping without a task or camera renderer."""
import unittest
import numpy as np
import warp as wp
from surgical_sim.backends.newton_robot import NewtonRobot


class MixedRobotTests(unittest.TestCase):
    def exercise_mixed_robot(self,profile=None):
        robot=NewtonRobot('psm',source='dev',scale=5.,contact_profile=profile,
            base_transform=wp.transform((0,0,1),(0,0,0,1)),
            secondary_base_transform=wp.transform((4,0,1),(0,0,0,1)),
            ecm_base_transform=wp.transform((8,0,1),(0,0,0,1)))
        self.assertEqual(robot.arm_prefixes,['psm','psm2','ecm'])
        for prefix in robot.arm_prefixes:
            self.assertIn(prefix+'_yaw_joint',robot.coordinates)
            self.assertIn(prefix+'_pitch_end_link',robot.bodies)
        robot.reset_joint({prefix+'_main_insertion_joint':.5 for prefix in robot.arm_prefixes})
        if profile is not None:
            from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
            WarpCoupledContactMotor(robot)
        before=robot.state.body_q.numpy().copy()
        robot.command({'psm_yaw_joint':.1,'psm2_yaw_joint':-.1,'ecm_yaw_joint':.15,
                       'ecm_pitch_end_joint':.2})
        np.testing.assert_array_equal(robot.state.body_q.numpy(),before)
        for name,coefficient in [('back',1),('bottom',-1),('top',-1),('front',1)]:
            self.assertAlmostEqual(float(robot.target[robot.coordinates[f'ecm_pitch_{name}_joint']]),.2*coefficient,places=6)
        for _ in range(24):robot.step()
        q=robot.measured_joints()
        self.assertGreater(q['psm_yaw_joint'],.01)
        self.assertLess(q['psm2_yaw_joint'],-.01)
        self.assertGreater(q['ecm_yaw_joint'],.01)
        self.assertTrue(np.isfinite(robot.state.body_q.numpy()).all())
        self.assertTrue(np.isfinite(robot.state.body_qd.numpy()).all())

    def test_two_psms_and_ecm_have_independent_commands(self):
        self.exercise_mixed_robot()

    def test_mixed_commands_through_warp_coupled_motor(self):
        from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
        self.exercise_mixed_robot(MatchBoardContactProfile())

    def test_reject_duplicate_ecm_role(self):
        with self.assertRaisesRegex(ValueError,'primary PSM'):
            NewtonRobot('ecm',ecm_base_transform=wp.transform())


if __name__=='__main__':unittest.main()

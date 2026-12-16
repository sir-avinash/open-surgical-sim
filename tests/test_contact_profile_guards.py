import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.source_motor import SourceResponseMotor


def array(value):return SimpleNamespace(numpy=lambda:np.array([value]))


class ContactProfileGuardTests(unittest.TestCase):
    def robot(self,contacts=0,constraints=0):
        r=NewtonRobot.__new__(NewtonRobot);r.contact_profile=MatchBoardContactProfile()
        r.contact_diagnostics={'peak_contacts':0,'peak_constraints':0}
        r.motor_controller=None;r.force_controllers=[];r.control=None
        r.state=SimpleNamespace(clear_forces=Mock());r.next_state=SimpleNamespace(clear_forces=Mock())
        r.model=SimpleNamespace(collide=Mock(return_value=SimpleNamespace(rigid_contact_count=array(contacts),rigid_contact_max=2048)))
        r.solver=SimpleNamespace(use_mujoco_cpu=False,step=Mock(),mjw_data=SimpleNamespace(
            naconmax=1024,njmax=4096,nefc=array(constraints)))
        return r

    def test_contact_overflow_is_rejected_before_integration(self):
        r=self.robot(contacts=1025)
        with self.assertRaisesRegex(RuntimeError,'contact capacity'):r.step()
        r.solver.step.assert_not_called()

    def test_constraint_overflow_is_reported_without_accepting_output_state(self):
        r=self.robot(constraints=4097);initial=r.state
        with self.assertRaisesRegex(RuntimeError,'constraint capacity'):r.step()
        self.assertEqual(r.solver.step.call_count,1);self.assertIs(r.state,initial)

    def test_unvalidated_controllers_and_large_steps_are_rejected(self):
        r=self.robot()
        with self.assertRaises(ValueError):r.step(substeps=1)
        r.force_controllers=[object()]
        with self.assertRaises(NotImplementedError):r.step()
        r.solver.step.assert_not_called()
        with self.assertRaisesRegex(ValueError,'native MuJoCo CPU'):SourceResponseMotor(r)

    def test_profile_rejects_invalid_numerical_configuration(self):
        for kwargs in ({'gap':float('nan')},{'mesh_margin':-1},{'response_time':0},{'contact_capacity':0},{'constraint_capacity':.5}):
            with self.assertRaises(ValueError):MatchBoardContactProfile(**kwargs)

if __name__=='__main__':unittest.main()

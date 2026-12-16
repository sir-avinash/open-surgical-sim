import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.backends.motor_contact import solve_motor_contact_rows


class MotorContactTests(unittest.TestCase):

    def test_contact_cannot_pull_and_motor_respects_force_limit(self):
        result=solve_motor_contact_rows(np.eye(2),[-100.,2.],.01,[3.])
        np.testing.assert_allclose(result.force,[3.,0.])
        self.assertGreater(result.row_velocity_error[1],0.)

    def test_shared_mass_couples_rows(self):
        inverse_mass=np.array([[2.,.4],[.4,1.]])
        J=np.array([[1.,0.],[-1.,1.]])
        free=np.array([-.2,-1.]);target=np.array([.3,0.])
        result=solve_motor_contact_rows(J@inverse_mass@J.T,J@free-target,.01,[1000.],iterations=1000,residual_threshold=1e-20)
        after=free+inverse_mass@J.T@result.impulse
        np.testing.assert_allclose(J@after,target,atol=1e-10)
        self.assertGreater(result.impulse[1],0.)

    def test_invalid_inputs_fail_before_solving(self):
        for W,error,dt,limits in [(np.eye(2),[0.],.01,[1.]),(np.array([[1.,2.],[2.,1.]]),[0.,0.],.01,[1.]),
                                   (np.eye(2),[0.,0.],0.,[1.]),(np.eye(2),[0.,0.],.01,[-1.])]:
            with self.assertRaises(ValueError):solve_motor_contact_rows(W,error,dt,limits)

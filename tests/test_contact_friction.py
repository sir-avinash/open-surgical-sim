import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.backends.motor_contact import solve_motor_contact_rows


class ContactFrictionTests(unittest.TestCase):

    def test_friction_references_and_bounds(self):
        # Shared motor/normal coordinate: friction must use the evolving
        # normal impulse, not the normal velocity or the motor force limit.
        J=np.array([[0.,1.],[0.,1.],[1.,0.]])
        r=solve_motor_contact_rows(J@J.T,[1.,0.,10.],.01,[2.],friction_normals=[1],friction_coefficients=[.5])
        np.testing.assert_allclose(r.force,[-2.,2.,-1.])
        for normals,coefficients in [([0],[.5]),([2],[.5]),([1],[-.1]),([1],[]),([1.5],[.5])]:
            with self.assertRaises(ValueError):
                solve_motor_contact_rows(J@J.T,[1.,0.,10.],.01,[2.],friction_normals=normals,friction_coefficients=coefficients)

import json
import hashlib
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.backends.motor_contact import solve_motor_contact_rows
from surgical_sim.backends.warp_constraints import solve_motor_contact_rows_warp


class SpinningFrictionTests(unittest.TestCase):

    def test_zero_normal_load_preserves_prior_spin_iteration_impulse(self):
        # Source spin loop skips a row when its normal impulse becomes zero.
        # Lateral cone projection has different behavior and remains unchanged.
        for solve in (solve_motor_contact_rows,solve_motor_contact_rows_warp):
            result=solve([[1,.9],[.9,1]],[-1,-10],1.,[],iterations=2,
                friction_normals=[0],friction_coefficients=[10.],spinning_count=1)
            np.testing.assert_allclose(result.impulse,[0.,9.1],atol=1e-12)

    def test_invalid_spin_order_rejected(self):
        for solve in (solve_motor_contact_rows,solve_motor_contact_rows_warp):
            for count in (-1,3):
                with self.assertRaises(ValueError):
                    solve(np.eye(3),[-1,1,1],.01,[],friction_normals=[0,0],friction_coefficients=[1,1],spinning_count=count)
            with self.assertRaises(ValueError):
                solve(np.eye(3),[-1,1,1],.01,[],friction_normals=[0,0],friction_coefficients=[1,1],
                    friction_pairs=[(1,2)],spinning_count=1)


if __name__=='__main__':unittest.main()

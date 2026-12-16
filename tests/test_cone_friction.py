import json
from functools import partial
from pathlib import Path
import unittest
import numpy as np
import warp as wp
from surgical_sim.backends.contact_geometry import bullet_tangent_basis
from surgical_sim.backends.motor_contact import solve_motor_contact_rows
from surgical_sim.backends.warp_constraints import solve_motor_contact_rows_warp


class ConeFrictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()


    def test_basis_and_pair_validation(self):
        for normal in [[0,0,1],[0,1,0],[1,0,0],[.6,0,.8]]:
            basis=bullet_tangent_basis(normal)
            np.testing.assert_allclose(basis@np.array(normal),0,atol=1e-12)
            np.testing.assert_allclose(basis@basis.T,np.eye(2),atol=1e-12)
        for pairs in [[(0,1)],[(1,1)],[(1,2),(1,2)],[(1.,2.)]]:
            with self.assertRaises(ValueError):
                solve_motor_contact_rows(np.eye(3),[-1.,1.,1.],.01,[],friction_normals=[0,0],
                    friction_coefficients=[.5,.5],friction_pairs=pairs)

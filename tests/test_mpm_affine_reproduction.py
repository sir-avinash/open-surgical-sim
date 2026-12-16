"""Manufactured affine-field check for the APIC interpolation contract."""
import os
import unittest
import numpy as np
import warp as wp
from surgical_sim.softbody.mpm import SurrolMPM, g2p


class MPMAffineReproduction(unittest.TestCase):
    def test_velocity_and_affine_gradient_reproduced_in_interior(self):
        device = os.environ.get('SURGICAL_MPM_TEST_DEVICE', 'cpu')
        # Off-diagonal terms distinguish transposition and axis-order mistakes.
        gradient = np.array([[.12, -.07, .03], [.04, -.09, .08], [-.06, .02, .11]], dtype=np.float32)
        offset = np.array([.17, -.21, .09], dtype=np.float32)
        positions = np.random.default_rng(83).uniform(.3, .7, (128, 3)).astype(np.float32)
        for n in (16, 32, 64):
            with self.subTest(grid_size=n):
                solver = SurrolMPM(positions, grid_size=n, gravity=0., device=device)
                coordinates = np.indices((n, n, n), dtype=np.float32).reshape(3, -1).T / n
                grid = coordinates @ gradient.T + offset
                solver.grid_v.assign(grid)
                wp.launch(g2p, len(positions), [solver.x, solver.v, solver.C, solver.grid_v, n, solver.dt], device=device)
                expected_velocity = positions @ gradient.T + offset
                np.testing.assert_allclose(solver.v.numpy(), expected_velocity, atol=1e-7, rtol=0)
                np.testing.assert_allclose(solver.C.numpy(), np.broadcast_to(gradient, (len(positions), 3, 3)), atol=1e-5, rtol=0)
                np.testing.assert_allclose(solver.x.numpy(), positions + solver.dt * expected_velocity, atol=6e-8, rtol=0)


if __name__ == '__main__':
    unittest.main()

"""APIC transfer invariants including the particles' affine angular momentum."""
import os
import unittest
import numpy as np
import warp as wp
from surgical_sim.softbody.mpm import SurrolMPM, p2g


class MPMTransferConservation(unittest.TestCase):
    def test_stressed_interior_transfer_conserves_momenta(self):
        device = os.environ.get('SURGICAL_MPM_TEST_DEVICE', 'cpu')
        rng = np.random.default_rng(91)
        positions = rng.uniform(.3, .7, (128, 3)).astype(np.float32)
        velocity = rng.normal(0, .2, (128, 3)).astype(np.float32)
        affine = rng.normal(0, .3, (128, 3, 3)).astype(np.float32)
        deformation = np.broadcast_to(np.diag([1.03, .98, 1.01]), (128, 3, 3)).astype(np.float32).copy()
        for n in (16, 32, 64):
            with self.subTest(grid_size=n):
                m = SurrolMPM(positions, grid_size=n, gravity=0, device=device)
                m.v.assign(velocity); m.C.assign(affine); m.F.assign(deformation)
                wp.launch(p2g, len(positions), [m.x, m.v, m.C, m.F, m.grid_v, m.grid_m,
                    m.grid_force, m.n, m.dt, m.mass, m.vol, m.mu, m.lam], device=device)
                grid_momentum = m.grid_v.numpy().astype(np.float64)
                coordinates = np.indices((n, n, n), dtype=np.float64).reshape(3, -1).T / n
                particle_momentum = m.mass * velocity.astype(np.float64)
                # Quadratic B-spline second moment D = dx^2 I / 4.
                spin = np.stack((affine[:,2,1]-affine[:,1,2], affine[:,0,2]-affine[:,2,0],
                                 affine[:,1,0]-affine[:,0,1]), axis=1).astype(np.float64)
                angular = np.cross(positions.astype(np.float64), particle_momentum).sum(axis=0)
                angular += m.mass / (4*n*n) * spin.sum(axis=0)
                scale = len(positions) * m.mass
                np.testing.assert_allclose(m.grid_m.numpy().sum(dtype=np.float64), scale, atol=scale*2e-7, rtol=0)
                np.testing.assert_allclose(grid_momentum.sum(axis=0), particle_momentum.sum(axis=0), atol=scale*2e-7, rtol=0)
                np.testing.assert_allclose(np.cross(coordinates, grid_momentum).sum(axis=0), angular, atol=scale*2e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()

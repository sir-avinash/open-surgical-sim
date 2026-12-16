import dataclasses
import unittest
import numpy as np
import warp as wp
from surgical_sim.studio import sampling
from surgical_sim.studio.catalog import MATERIALS
from surgical_sim.studio.deformable import BOX, SPHERE, ColliderSet, StudioMPM

FLOOR = 3.38
CUDA = wp.is_cuda_available()
EMPTY = ColliderSet(np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))


def box(center, half, velocity=(0., 0., 0.), friction=1.2):
    return ColliderSet(np.array([BOX]), np.array([center], float), np.eye(3)[None], np.array([half], float),
                       np.array([velocity], float), np.zeros((1, 3)), np.array([friction]))


def world(material='tissue', kind='block', size=(.08, .08, .04), pinned=None, **overrides):
    mpm = StudioMPM(np.array([2.5, -.24, FLOOR - .03]), n=96, size=.48, floor_z=FLOOR, device='cuda:0')
    rng = np.random.RandomState(0)
    pts = sampling.place(sampling.primitive_points(kind, size, mpm.spacing, rng), (2.74, 0.), FLOOR, 0, .6 * mpm.dx)
    mask = None if pinned is None else pinned(pts)
    mpm.add_asset('a', pts, dataclasses.replace(MATERIALS[material], **overrides), pinned=mask)
    mpm.finalize()
    mpm.set_colliders(EMPTY)
    return mpm


@unittest.skipUnless(CUDA, 'the deformable solver needs a CUDA device')
class MpmTests(unittest.TestCase):
    def test_block_settles_on_the_table_without_sinking_or_drifting(self):
        mpm = world()
        start = mpm.particle_positions().mean(axis=0)
        mpm.step(.6)
        p = mpm.particle_positions()
        self.assertGreater(p[:, 2].min(), FLOOR - mpm.dx)
        self.assertLess(p[:, 2].min() - FLOOR, 1.6 * mpm.dx)
        self.assertLess(np.linalg.norm(p.mean(axis=0)[:2] - start[:2]), .003)
        self.assertLess(start[2] - p.mean(axis=0)[2], .006)
        self.assertTrue(np.isfinite(p).all())

    def test_time_step_follows_the_stiffest_material(self):
        soft, stiff = world(young=2000.), world(young=60000.)
        self.assertLess(stiff.dt, soft.dt)
        self.assertLessEqual(soft.dt, 5e-4)

    def test_reaction_force_on_a_pressing_collider_grows_with_depth(self):
        mpm = world()
        mpm.step(.2)
        top = FLOOR + .04
        z, speed, readings = top + .012, .03, {}
        for step in range(int(.045 / speed * 60)):                      # lower continuously, as a tool does
            z -= speed / 60
            mpm.set_colliders(box((2.74, 0., z), (.02, .02, .01), (0., 0., -speed)))
            mpm.step(1 / 60)
            depth = top - (z - .01)
            for mark in (.004, .010, .016):
                if mark not in readings and depth >= mark:
                    mpm.pop_forces()
                    mpm.step(1 / 60)
                    readings[mark] = mpm.pop_forces()['force'][0, 2]
        self.assertEqual(len(readings), 3)
        values = [readings[k] for k in sorted(readings)]
        self.assertTrue(all(v > 0 for v in values), values)               # tissue pushes the collider up
        self.assertTrue(values[0] < values[1] < values[2], values)

    def _residual_height_loss(self, material):
        """Compress a block 40% with a flat platen, release it, and return how much lower it stays (m)."""
        mpm = world(material, 'block', (.08, .08, .06))
        mpm.step(.3)
        top = lambda positions: np.percentile(positions[:, 2], 95)       # robust to the odd stray particle
        height = top(mpm.particle_positions())
        z = height + .01
        for step in range(30):                                          # lower the platen 3 cm in half a second
            z -= .06 / 60
            mpm.set_colliders(box((2.74, 0., z), (.06, .06, .01), (0., 0., -.06)))
            mpm.step(1 / 60)
        mpm.set_colliders(EMPTY)
        mpm.step(2.0)
        p = mpm.particle_positions()
        self.assertTrue(np.isfinite(p).all())
        return float(height - top(p))

    def test_elastic_tissue_recovers_but_dough_stays_compressed(self):
        elastic, dough = self._residual_height_loss('tissue'), self._residual_height_loss('dough')
        self.assertLess(elastic, .004)
        self.assertGreater(dough, .01)

    def _pull(self, material, pin=True, seconds=6.0, **overrides):
        mpm = world(material, 'strip', (.20, .022, .02), pinned=(lambda pts: pts[:, 0] < pts[:, 0].min() + .012) if pin else None, **overrides)
        mpm.step(.2)
        x0 = mpm.particle_positions()[:, 0].max()
        peak, history = 0., []
        for step in range(int(seconds * 30)):
            mpm.set_colliders(box((x0 - .012 + .035 * step / 30, 0., FLOOR + .02), (.012, .014, .02), (.035, 0., 0.)))
            mpm.step(1 / 30)
            tension = -mpm.pop_forces()['force'][0, 0]                  # the tissue pulls the collider back
            history.append(tension)
            peak = max(peak, tension)
        return mpm, np.array(history), peak

    def test_tearable_tissue_tears_with_a_force_peak_and_drop_but_elastic_does_not(self):
        torn, history, peak = self._pull('membrane', tear_stretch=1.5)
        self.assertGreater(float(torn.damage.numpy().mean()), .001)
        self.assertGreater(peak, 1.0)
        self.assertLess(history[-15:].mean(), .5 * peak)                # load collapses after the tear
        elastic, history_e, peak_e = self._pull('tissue')
        self.assertEqual(float(elastic.damage.numpy().sum()), 0.)
        self.assertGreater(peak_e, 1.0)

    def test_pinned_particles_stay_exactly_in_place(self):
        mpm, _, _ = self._pull('tissue', seconds=2.)
        pinned = mpm.pinned.numpy().astype(bool)
        self.assertGreater(pinned.sum(), 100)
        np.testing.assert_allclose(mpm.particle_positions()[pinned], mpm.rest[pinned], atol=1e-6)

    def test_reset_restores_positions_and_heals_tears(self):
        mpm, _, _ = self._pull('membrane', seconds=6., tear_stretch=1.5)
        self.assertGreater(float(mpm.damage.numpy().sum()), 0.)
        mpm.reset()
        np.testing.assert_array_equal(mpm.particle_positions(), mpm.rest)
        self.assertEqual(float(mpm.damage.numpy().sum()), 0.)
        self.assertTrue(np.allclose(mpm.F.numpy(), np.eye(3)))

    def test_surface_mesh_is_consistent_and_marks_pinned_and_strained_regions(self):
        mpm, _, _ = self._pull('tissue', seconds=3.)
        (surface,) = mpm.surfaces()
        v, f = surface['vertices'], surface['faces']
        self.assertGreater(len(v), 500)
        self.assertLess(f.max(), len(v))
        self.assertTrue(np.isfinite(v).all() and np.isfinite(surface['normals']).all())
        self.assertGreater(surface['fixed'].max(), .5)                      # the pinned end is flagged
        self.assertGreater(surface['strain'].max(), .02)
        stats = surface['stats']
        self.assertGreater(stats['max_stretch'], 1.05)

    def test_particles_outside_the_domain_are_rejected(self):
        mpm = StudioMPM(np.array([2.5, -.24, FLOOR - .03]), n=96, size=.48, floor_z=FLOOR, device='cuda:0')
        with self.assertRaises(ValueError):
            mpm.add_asset('far', np.array([[0., 0., 0.]]), MATERIALS['tissue'])
        with self.assertRaises(ValueError):
            mpm.add_asset('nan', np.array([[np.nan, 2.7, 3.4]]), MATERIALS['tissue'])


if __name__ == '__main__':
    unittest.main()

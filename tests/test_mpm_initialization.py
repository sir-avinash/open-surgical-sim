import tempfile
import unittest
from pathlib import Path

import numpy as np

from surgical_sim.softbody.initialization import source_particles
from surgical_sim.softbody.mpm import SurrolMPM


class InitializationTests(unittest.TestCase):
    def test_source_cube_distribution_and_seed(self):
        points = source_particles(seed=12)
        self.assertEqual(points.shape, (24000, 3))
        np.testing.assert_array_equal(points, source_particles(seed=12))
        self.assertTrue(np.all(points >= [.1, .2, .05]))
        self.assertTrue(np.all(points < [.4, .5, .1]))
        np.testing.assert_allclose(points.mean(axis=0), [.25, .35, .075], atol=.002)
        self.assertFalse(np.array_equal(points, source_particles(seed=13)))

    def test_model_matches_source_offset_sampling_and_does_not_mutate(self):
        points = np.random.RandomState(4).uniform(.2, .6, (128, 3)).astype(np.float32)
        before = points.copy()
        # Independent transcription of source init_model, including RandomState choice.
        expected = points.copy(); expected[:, 0] += .1; expected[:, 2] += .01
        indices = np.random.RandomState(17).choice(list(range(128)), size=32, replace=False)
        actual = source_particles(points, count=32, seed=17)
        np.testing.assert_array_equal(actual, expected[indices])
        np.testing.assert_array_equal(points, before)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npy'; np.save(path, points)
            np.testing.assert_array_equal(source_particles(path, count=32, seed=17), actual)
            np.save(path, np.array([{'untrusted': True}], dtype=object))
            with self.assertRaises(ValueError): source_particles(path, count=1)

    def test_reset_matches_fresh_trajectory_and_invalid_reset_is_atomic(self):
        points = source_particles(count=128, seed=14)
        m = SurrolMPM(points)
        m.sdf.fill_(-1.)
        m.collider_velocity.fill_([.02, 0., 0.])
        m.step(3)
        before = m.positions().copy()
        for invalid in (points[:-1], np.full_like(points, np.nan), np.zeros_like(points)):
            with self.assertRaises(ValueError): m.reset(invalid)
            np.testing.assert_array_equal(m.positions(), before)
        m.reset(points)
        fresh = SurrolMPM.from_source(count=128, seed=14)
        for name in ('x', 'v', 'C', 'F', 'grid_v', 'grid_m', 'grid_force', 'sdf', 'collider_velocity'):
            np.testing.assert_array_equal(getattr(m,name).numpy(), getattr(fresh,name).numpy())
        m.step(5); fresh.step(5)
        np.testing.assert_array_equal(m.positions(), fresh.positions())
        np.testing.assert_array_equal(m.F.numpy(), fresh.F.numpy())

    def test_invalid_model_and_count(self):
        for count in (0, -1):
            with self.assertRaises(ValueError): source_particles(count=count)
        with self.assertRaises(TypeError): source_particles(count=1.5)
        for data in (np.zeros((5,2)), np.full((5,3),np.inf), [['a']*3]*5):
            with self.assertRaises(ValueError): source_particles(data,count=2)
        with self.assertRaises(ValueError): source_particles(np.zeros((5,3)),count=6)


if __name__ == '__main__': unittest.main()

"""NeedleRings geometry: ring passage test, arc parametrisation, target-ring randomisation and plane frames (no physics)."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vantage.tasks import needle_rings_oracle as ro
from vantage.tasks import needle_rings_regrasp as v1
from vantage.tasks import needle_rings_regrasp_v3 as v3


class RingPassage(unittest.TestCase):
    def straight(self, offset):
        s = np.linspace(-.05, .05, 101)
        return np.c_[s, np.full_like(s, offset), np.zeros_like(s)]

    def test_wire_through_the_hole_passes(self):
        ok, info = ro.ring_passage(self.straight(0.), [0, 0, 0], [1, 0, 0])
        self.assertTrue(ok)
        self.assertEqual(len(info['crossings']), 1)
        self.assertLess(info['crossings'][0]['rho'], 1e-9)

    def test_wire_outside_the_hole_does_not_pass(self):
        ok, info = ro.ring_passage(self.straight(ro.RING_HOLE_R + .005), [0, 0, 0], [1, 0, 0])
        self.assertFalse(ok)
        self.assertEqual(len(info['crossings']), 1)

    def test_wire_radius_counts(self):
        edge = ro.RING_HOLE_R - ro.WIRE_R / 2
        self.assertFalse(ro.ring_passage(self.straight(edge), [0, 0, 0], [1, 0, 0])[0])
        self.assertTrue(ro.ring_passage(self.straight(ro.RING_HOLE_R - 2 * ro.WIRE_R), [0, 0, 0], [1, 0, 0])[0])

    def test_arc_that_barely_crosses_is_not_a_passage(self):
        s = np.linspace(-.005, .05, 60)       # only 5 mm of arc before the plane, min_side is 12 mm
        arc = np.c_[s, np.zeros_like(s), np.zeros_like(s)]
        self.assertFalse(ro.ring_passage(arc, [0, 0, 0], [1, 0, 0])[0])

    def test_no_crossing_no_passage(self):
        arc = self.straight(0.) + np.array([.2, 0, 0])
        ok, info = ro.ring_passage(arc, [0, 0, 0], [1, 0, 0])
        self.assertFalse(ok); self.assertEqual(info['crossings'], [])

    def test_axis_is_normalised_and_sign_free(self):
        a = ro.ring_passage(self.straight(0.), [0, 0, 0], [5, 0, 0])[0]
        b = ro.ring_passage(self.straight(0.), [0, 0, 0], [-2, 0, 0])[0]
        self.assertTrue(a and b)


class NeedleArc(unittest.TestCase):
    def test_arc_points_lie_on_the_needle_circle_and_span_a_half_turn(self):
        pts = ro.needle_arc_points([1., 2., 3.], .7)
        r = np.linalg.norm(pts[:, :2] - [1., 2.], axis=1)
        self.assertTrue(np.allclose(r, ro.NEEDLE_R))
        self.assertTrue(np.allclose(pts[:, 2], 3.))
        chord = np.linalg.norm(pts[0] - pts[-1])
        self.assertAlmostEqual(chord, 2 * ro.NEEDLE_R, places=9)

    def test_arc_points_R_matches_yaw_version_for_a_yaw_rotation(self):
        yaw = .4
        a = ro.needle_arc_points([0, 0, 0], yaw)
        b = v1.arc_points_R(np.zeros(3), Rotation.from_euler('z', yaw))
        self.assertTrue(np.allclose(a, b))

    def test_arc_local_xy_is_on_the_circle_and_mirrors(self):
        for a in (-60., 0., 33., 60.5):
            p = v1.arc_local_xy(a)
            self.assertAlmostEqual(float(np.linalg.norm(p)), v1.NEEDLE_R)
        self.assertTrue(np.allclose(v1.arc_local_xy(0.), [-v1.NEEDLE_R, 0.], atol=1e-12))

    def test_wrap(self):
        self.assertAlmostEqual(ro.wrap(3 * np.pi / 2), -np.pi / 2)
        self.assertAlmostEqual(ro.wrap(-.3), -.3)


class TargetRing(unittest.TestCase):
    def test_deterministic_per_seed_and_inside_the_pool(self):
        for seed in range(30):
            a = v3.random_target_ring(seed)
            self.assertEqual(a, v3.random_target_ring(seed))
            self.assertIn(a, v1.RING_IDS)

    def test_pool_is_respected_and_all_rings_occur(self):
        draws = {v3.random_target_ring(s) for s in range(200)}
        self.assertEqual(draws, set(v1.RING_IDS))
        self.assertTrue({v3.random_target_ring(s, pool=(7, 12)) for s in range(50)} <= {7, 12})

    def test_separate_stream_from_the_needle_seed(self):
        self.assertGreater(len({v3.random_target_ring(s) for s in range(8)}), 1)

    def test_constructor_rejects_unknown_rings(self):
        with self.assertRaises(ValueError):
            v3.NeedleRingsRegraspV3(0, target_ring=99)

    def test_via_points_exist_only_for_the_outer_rings(self):
        self.assertEqual(set(v3.VIA), {7, 10})


class PlaneFrame(unittest.TestCase):
    def test_frame_is_orthonormal_and_h_faces_the_ring_axis(self):
        for ra in ([1., 0, 0], [-1., .2, 0.]):
            ra = np.asarray(ra) / np.linalg.norm(ra)
            h, w, n, C = v3.plane_frame(np.array([2.7, 0., 3.5]), ra)
            for v in (h, w, n):
                self.assertAlmostEqual(float(np.linalg.norm(v)), 1.)
            self.assertAlmostEqual(float(h @ w), 0., places=9)
            self.assertAlmostEqual(float(w @ n), 0., places=9)
            self.assertGreaterEqual(float(h @ ra), 0.)
            self.assertAlmostEqual(float(np.linalg.norm(C - [2.7, 0., 3.5])), v3.NEEDLE_R)

    def test_needle_rot_is_a_proper_rotation(self):
        h, w, n, _ = v3.plane_frame(np.zeros(3), np.array([1., 0, 0]))
        R = v3.needle_rot(1.2, h, w, n)
        self.assertAlmostEqual(float(np.linalg.det(R.as_matrix())), 1.)

    def test_loc_pt_radius_and_grasp_direction_is_unit(self):
        self.assertAlmostEqual(float(np.linalg.norm(v3.loc_pt(33.))), v3.NEEDLE_R)
        d = v3.dloc_from(33., np.deg2rad(50.), np.deg2rad(60.))
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.)

    def test_wall_clearance_zero_in_hole_centre_positive_far_away(self):
        rc, ra = np.zeros(3), np.array([1., 0, 0])
        inside = v3.ring_wall_clearance(np.array([[0., 0., 0.]]), rc, ra)
        far = v3.ring_wall_clearance(np.array([[0., .2, 0.]]), rc, ra)
        self.assertGreater(far, inside)
        self.assertGreater(far, .1)

    def test_interp_ends_at_target_and_respects_step_limits(self):
        r0, r1 = Rotation.identity(), Rotation.from_euler('z', .8)
        out = v3.interp([0, 0, 0], r0, [.1, 0, 0], r1)
        p, r = out[-1]
        self.assertTrue(np.allclose(p, [.1, 0, 0])); self.assertAlmostEqual((r * r1.inv()).magnitude(), 0., places=9)
        steps = [np.linalg.norm(b[0] - a[0]) for a, b in zip(out[:-1], out[1:])]
        self.assertLessEqual(max(steps), .02 + 1e-9)


class Constants(unittest.TestCase):
    def test_ring_ids_are_the_six_outer_and_centre_rings(self):
        self.assertEqual(sorted(v1.RING_IDS), [7, 8, 9, 10, 11, 12])
        self.assertEqual(ro.GOAL_RING, 8)

    def test_success_thresholds(self):
        self.assertEqual((v1.HOLD_STEPS, v1.TIP_UP_MAX_DEG), (5, 10.))

    def test_oracle_phase_list_ends_in_hold(self):
        self.assertEqual(v3.NeedleRingsRegraspV3Oracle.V3[-2:], ('v3_hold', 'v3fail'))


if __name__ == '__main__':
    unittest.main()

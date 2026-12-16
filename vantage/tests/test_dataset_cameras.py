"""Camera sampling for the dataset: descriptors, held-out set, intrinsics/extrinsics labels, projection and acceptance rules."""
import unittest

import numpy as np

from vantage.dataset import cameras as CM, config as C

S = CM.S


def episode_points(rng, n=40):
    """A tracked point cloud around a work area, in simulator units."""
    return np.array([2.7, 0.0, 3.5]) + rng.uniform([-.12, -.12, 0], [.12, .12, .15], (n, 3))


class Descriptors(unittest.TestCase):
    def test_unit_cube_round_trip(self):
        u = np.random.default_rng(0).uniform(size=(10, 4))
        self.assertTrue(np.allclose(CM.to_unit(CM.from_unit(u)), u))
        self.assertTrue(np.allclose(CM.from_unit([0, 0, 0, 0]), [C.CAM_AZ_REL[0], C.CAM_EL[0], C.CAM_VFOV[0], C.CAM_DIST_BACKOFF[0]]))

    def test_heldout_set_is_deterministic_spread_out_and_inside_the_cube(self):
        a, b = CM.heldout_set(), CM.heldout_set()
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.shape, (C.HELDOUT_N, 4))
        self.assertTrue(((a >= 0) & (a <= 1)).all())
        d = np.linalg.norm(a[:, None] - a[None], axis=-1) + np.eye(len(a)) * 9
        self.assertGreater(d.min(), C.HELDOUT_RADIUS)       # farthest-point selection keeps them apart

    def test_ranges_match_the_documented_ones(self):
        self.assertEqual((C.CAM_AZ_REL, C.CAM_EL, C.CAM_VFOV), ((-60., 60.), (30., 70.), (35., 60.)))
        self.assertEqual((C.K_CAMERAS, C.HELDOUT_SLOTS, C.IMG), (10, 2, 256))


class Geometry(unittest.TestCase):
    def test_look_at_cv_is_a_right_handed_opencv_frame(self):
        eye, target = np.array([3., 1., 4.]), np.array([2.7, 0., 3.5])
        R = CM.look_at_cv(eye, target)
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-12))
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.)
        fwd = (target - eye) / np.linalg.norm(target - eye)
        self.assertTrue(np.allclose(R[:, 2], fwd))                       # z forward
        self.assertLess(R[2, 1], 0.)                                     # image-down (camera y) has a negative world z component

    def test_projection_puts_the_target_at_the_image_centre_and_down_is_down(self):
        eye, target = np.array([3., 1., 4.]), np.array([2.7, 0., 3.5])
        R = CM.look_at_cv(eye, target)
        f = 128 / np.tan(np.radians(45) / 2)
        uv, z = CM.project_cv(np.array([target, target + [0, 0, -.1]]), eye, R, f)
        self.assertTrue(np.allclose(uv[0], [128, 128], atol=1e-9))
        self.assertGreater(uv[1, 1], uv[0, 1])                          # lower in the world = larger v (down in the image)
        self.assertTrue((z > 0).all())

    def test_focal_length_from_the_vertical_field_of_view(self):
        rng = np.random.default_rng(1)
        pts = episode_points(rng)
        cam, why = CM.make_camera(pts, 0., CM.from_unit([.5, .5, .5, .1]))
        self.assertIsNone(why)
        K, T = CM.labels_for(cam)
        self.assertAlmostEqual(K[0, 0], 128 / np.tan(np.radians(cam['vfov_deg']) / 2))
        self.assertEqual((K[0, 2], K[1, 2], K[2, 2], K[0, 1]), (128., 128., 1., 0.))
        self.assertTrue(np.allclose(T[:3, 3], cam['eye'] / S * 1000.))      # extrinsic translation is in real millimetres
        self.assertTrue(np.allclose(T[:3, :3], cam['R_wc']))


class CameraAcceptance(unittest.TestCase):
    def setUp(self):
        self.pts = episode_points(np.random.default_rng(2))

    def test_accepted_camera_keeps_every_point_inside_the_frame(self):
        for az in (-50., 0., 55.):
            cam, why = CM.make_camera(self.pts, 10., CM.from_unit([(az + 60) / 120, .5, .4, .2]))
            self.assertIsNone(why)
            uv, z = CM.project_cv(self.pts, cam['eye'], cam['R_wc'], cam['f_px'])
            self.assertTrue((z > 0).all())
            self.assertLess(float(np.abs((uv - 128) / 128).max()), C.MAX_NDC_EDGE)
            self.assertGreaterEqual(cam['box_frac'], C.MIN_BOX_FRAC)
            self.assertAlmostEqual(cam['az_rel'], az, places=6)

    def test_backoff_never_shrinks_below_the_descriptor(self):
        cam, _ = CM.make_camera(self.pts, 0., CM.from_unit([.5, .5, .5, .9]))
        self.assertGreaterEqual(cam['backoff'], CM.from_unit([.5, .5, .5, .9])[3] - 1e-9)

    def test_a_link_next_to_the_eye_extends_the_backoff(self):
        base, _ = CM.make_camera(self.pts, 0., CM.from_unit([.5, .5, .5, 0.]))
        obstacle = base['eye'][None] + np.array([[.1, 0, 0]])
        cam, why = CM.make_camera(self.pts, 0., CM.from_unit([.5, .5, .5, 0.]), obstacles=obstacle)
        if cam is not None:
            self.assertGreater(cam['backoff'], base['backoff'])
            self.assertGreaterEqual(cam['chain_clear'], C.CAM_ROBOT_CLEARANCE)
        else:
            self.assertIn('robot link', why)

    def test_thin_needle_is_rejected(self):
        needle = np.tile(self.pts.mean(0), (5, 1))
        cam, why = CM.make_camera(self.pts, 0., CM.from_unit([.5, .5, .1, 1.]), needle=needle)
        # a needle only 1 mm wide cannot reach 1.2 px at a wide field of view and long range; the rule reports why
        if cam is None:
            self.assertIn('needle wire', why)
        else:
            self.assertGreaterEqual(cam['needle_px'], C.NEEDLE_MIN_PX)

    def test_tiny_point_sets_fail_the_box_fraction_rule(self):
        tiny = self.pts[:1] + np.random.default_rng(3).normal(0, 1e-5, (6, 3))
        cam, why = CM.make_camera(tiny, 0., CM.from_unit([.5, .5, .5, .5]))
        self.assertIsNone(cam)
        self.assertIn('box fraction', why)


class Sampling(unittest.TestCase):
    def test_sample_cameras_slots_heldout_flags_and_determinism(self):
        pts = episode_points(np.random.default_rng(4))
        cams, log = CM.sample_cameras(pts, 0., seed=1000, k=10)
        self.assertEqual(len(cams), 10)
        self.assertEqual([c['heldout'] for c in cams], [False] * 8 + [True] * 2)
        again, _ = CM.sample_cameras(pts, 0., seed=1000, k=10)
        self.assertTrue(all(np.allclose(a['eye'], b['eye']) for a, b in zip(cams, again)))
        other, _ = CM.sample_cameras(pts, 0., seed=1001, k=10)
        self.assertFalse(all(np.allclose(a['eye'], b['eye']) for a, b in zip(cams, other)))

    def test_training_cameras_stay_outside_the_heldout_region_and_apart(self):
        pts = episode_points(np.random.default_rng(5))
        cams, _ = CM.sample_cameras(pts, 0., seed=7, k=10)
        H = CM.heldout_set()
        train = [np.array(c['unit']) for c in cams if not c['heldout']]
        for u in train:
            self.assertGreaterEqual(np.linalg.norm(H - u, axis=1).min(), C.HELDOUT_RADIUS)
        for i in range(len(train)):
            for j in range(i):
                self.assertGreaterEqual(np.linalg.norm(train[i] - train[j]), .12)
        held = [np.array(c['unit']) for c in cams if c['heldout']]
        for u in held:
            self.assertLessEqual(np.linalg.norm(H - u, axis=1).min(), C.HELDOUT_RADIUS / 2 * 2.1)

    def test_descriptor_row_layout(self):
        pts = episode_points(np.random.default_rng(6))
        cams, _ = CM.sample_cameras(pts, 20., seed=3, k=4, n_heldout=1)
        row = CM.descriptor_row(cams[-1], 20.)
        self.assertEqual(row.shape, (6,))
        self.assertEqual(row[5], 1.)                                    # held-out flag
        self.assertAlmostEqual(float(row[3]), cams[-1]['vfov_deg'], places=4)
        self.assertAlmostEqual(float(row[4]), cams[-1]['az_rel'], places=4)
        self.assertAlmostEqual(float(row[2]), cams[-1]['dist'] / S * 1000., places=2)


if __name__ == '__main__':
    unittest.main()

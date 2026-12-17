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
        m = C.HELDOUT_RADIUS / 2
        self.assertTrue(((a >= m) & (a <= 1 - m)).all())          # inset: the jitter of a held-out camera never needs clipping
        d = np.linalg.norm(a[:, None] - a[None], axis=-1) + np.eye(len(a)) * 9
        self.assertGreater(d.min(), C.HELDOUT_RADIUS)       # farthest-point selection keeps them apart

    def test_ranges_match_the_documented_ones(self):
        self.assertEqual((C.CAM_AZ_REL, C.CAM_EL, C.CAM_VFOV), ((-90., 90.), (20., 75.), (28., 68.)))
        self.assertEqual((C.K_CAMERAS, C.HELDOUT_SLOTS, C.IMG), (10, 2, 256))


class TaskRanges(unittest.TestCase):
    def test_task_windows_override_only_the_named_axes(self):
        lo, hi = CM.ranges_for('regrasp')
        self.assertEqual((lo[0], hi[0]), (90., 270.))
        self.assertEqual((lo[1], hi[1], lo[2], hi[2]), (C.CAM_EL[0], C.CAM_EL[1], C.CAM_VFOV[0], C.CAM_VFOV[1]))
        self.assertEqual(tuple(CM.ranges_for('peg')[0][:3]), (C.CAM_AZ_REL[0], C.CAM_EL[0], C.CAM_VFOV[0]))
        self.assertTrue(np.allclose(CM.from_unit(CM.to_unit([120., 40., 45., 1.1], 'regrasp'), 'regrasp'), [120., 40., 45., 1.1]))

    def test_every_task_window_is_at_least_as_wide_as_the_registered_spread(self):
        for t in C.TASKS:
            lo, hi = CM.ranges_for(t)
            self.assertGreaterEqual(hi[0] - lo[0], C.THRESHOLDS['az_spread_deg_min'] + 30)
            self.assertGreaterEqual(hi[1] - lo[1], C.THRESHOLDS['el_spread_deg_min'] + 10)
            self.assertGreaterEqual(hi[2] - lo[2], C.THRESHOLDS['fov_spread_deg_min'] + 10)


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
            cam, why = CM.make_camera(self.pts, 10., CM.from_unit([(az + 90) / 180, .5, .4, .2]))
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


class Distinctness(unittest.TestCase):
    """Regression for check F4: two held-out cameras of one episode shared the clamped vertical fov (identical intrinsics) because the jittered held-out
    descriptor was clipped to the cube, which put both on the lower fov bound."""

    def test_no_two_cameras_of_an_episode_share_intrinsics_or_pose(self):
        pts = episode_points(np.random.default_rng(8))
        for seed in range(3000, 3030):
            cams, _ = CM.sample_cameras(pts, 0., seed=seed, k=10)
            fov = np.array([c['vfov_deg'] for c in cams])
            d = np.abs(fov[:, None] - fov[None]) + np.eye(len(fov)) * 99
            self.assertGreaterEqual(float(d.min()), C.MIN_CAM_FOV_DEG, seed)
            f = [CM.labels_for(c)[0][0, 0] for c in cams]
            self.assertEqual(len(set(f)), len(f))
            eyes = np.array([c['eye'] for c in cams])
            self.assertGreater(float((np.linalg.norm(eyes[:, None] - eyes[None], axis=-1) + np.eye(len(eyes)) * 9).min()), 1e-3)
            for c in cams:
                u = np.array(c['unit']); self.assertTrue(((u > 0) & (u < 1)).all())     # nothing sits exactly on the region boundary

    def test_heldout_points_of_every_task_are_distinct_and_deterministic(self):
        for t in C.TASKS:
            a, b = CM.heldout_set(t), CM.heldout_set(t)
            self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(CM.heldout_set('peg'), CM.heldout_set('rings')))


    def test_the_two_heldout_cameras_come_from_distinct_heldout_points(self):
        """The second cause of the F4 collision: after twelve failed tries a slot moved on to the next held-out point, which could be the one the other slot had taken."""
        pts = episode_points(np.random.default_rng(10))
        H = CM.heldout_set('peg')
        for seed in range(3000, 3040):
            cams, _ = CM.sample_cameras(pts, 0., seed=seed, k=10, task='peg')
            held = [np.array(c['unit']) for c in cams if c['heldout']]
            nearest = [int(np.argmin(np.linalg.norm(H - u, axis=1))) for u in held]
            self.assertEqual(len(set(nearest)), 2, seed)


class SpreadOfAnEpisode(unittest.TestCase):
    def test_stratified_training_cameras_reach_the_registered_spread_in_free_space(self):
        pts = episode_points(np.random.default_rng(9))
        th = C.THRESHOLDS
        for seed in range(3000, 3020):
            cams, _ = CM.sample_cameras(pts, 0., seed=seed, k=10)
            d = np.stack([CM.descriptor_row(c, 0.) for c in cams])
            self.assertGreaterEqual(np.ptp(d[:, 4]), th['az_spread_deg_min'], seed)
            self.assertGreaterEqual(np.ptp(d[:, 1]), th['el_spread_deg_min'], seed)
            self.assertGreaterEqual(np.ptp(d[:, 3]), th['fov_spread_deg_min'], seed)
            self.assertGreater(np.ptp(d[:, 2]), 0.)


class TargetBall(unittest.TestCase):
    def test_ball_in_frame_and_occluded_by_a_chain_point_on_the_line(self):
        eye = np.array([0., -3., 0.]); ball = np.array([0., 0., 0.])
        R = CM.look_at_cv(eye, ball)
        clear = [np.array([[1., 1., 1.]])] * 4
        self.assertEqual(CM.ball_visible_fraction(eye, R, 300., ball, clear), 1.0)
        blocked = [np.array([[0., -1.5, 0.01]])] * 2 + clear[:2]            # on the segment in half of the frames
        self.assertAlmostEqual(CM.ball_visible_fraction(eye, R, 300., ball, blocked), 0.5)
        self.assertEqual(CM.ball_visible_fraction(eye, R, 300., np.array([5., 0., 0.]), clear), 0.0)      # outside the image

    def test_camera_with_an_occluded_ball_is_rejected(self):
        pts = episode_points(np.random.default_rng(2))
        centre = pts.mean(0)
        cam, why = CM.make_camera(pts, 0., CM.from_unit([.5, .5, .4, .2]))
        line = [np.array([(cam['eye'] + centre) / 2])] * 5                    # a chain point on the eye-ball line in every frame
        bad, why = CM.make_camera(pts, 0., CM.from_unit([.5, .5, .4, .2]), ball=(centre, line))
        self.assertIsNone(bad); self.assertIn('target ball', why)
        ok, _ = CM.make_camera(pts, 0., CM.from_unit([.5, .5, .4, .2]), ball=(centre, [np.array([[50., 50., 50.]])] * 5))
        self.assertIsNotNone(ok); self.assertEqual(ok['ball_frac'], 1.0)


class Resample(unittest.TestCase):
    def test_a_replacement_stays_in_its_region_is_distinct_and_deterministic(self):
        pts = episode_points(np.random.default_rng(11))
        cams, _ = CM.sample_cameras(pts, 0., seed=3001, k=10, task='peg')
        H = CM.heldout_set('peg')
        for slot in (2, 9):
            a = CM.resample_camera(pts, 0., 3001, cams, slot, 1, task='peg'); b = CM.resample_camera(pts, 0., 3001, cams, slot, 1, task='peg')
            self.assertIsNotNone(a); self.assertTrue(np.allclose(a['eye'], b['eye']))
            self.assertEqual(a['heldout'], cams[slot]['heldout'])
            others = [c for i, c in enumerate(cams) if i != slot]
            self.assertGreater(min(abs(c['vfov_deg'] - a['vfov_deg']) for c in others), C.MIN_CAM_FOV_DEG)
            u = np.array(a['unit']); dist = np.linalg.norm(H - u, axis=1).min()
            (self.assertLessEqual if a['heldout'] else self.assertGreaterEqual)(dist, C.HELDOUT_RADIUS if not a['heldout'] else C.HELDOUT_RADIUS / 2 * 2.1)
        self.assertFalse(np.allclose(CM.resample_camera(pts, 0., 3001, cams, 2, 1, task='peg')['eye'], CM.resample_camera(pts, 0., 3001, cams, 2, 2, task='peg')['eye']))

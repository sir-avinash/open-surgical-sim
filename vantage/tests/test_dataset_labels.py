"""Quaternion and camera-frame label maths, load-time noise formulas and action construction (numpy only)."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vantage.dataset import labels as L, noise as N


def random_pose(rng, shape=(5, 2)):
    p = rng.uniform(-100, 100, shape + (3,))
    q = Rotation.random(int(np.prod(shape)), random_state=int(rng.integers(1 << 30))).as_quat().reshape(shape + (4,))
    return np.concatenate([p, q], -1)


def random_T(rng):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
    T[:3, 3] = rng.uniform(-500, 500, 3)
    return T


class Quaternions(unittest.TestCase):
    def test_matches_scipy(self):
        rng = np.random.default_rng(0)
        a = Rotation.random(20, random_state=1); b = Rotation.random(20, random_state=2)
        prod = L.quat_mul(a.as_quat(), b.as_quat())
        self.assertTrue(np.allclose(Rotation.from_quat(prod).as_matrix(), (a * b).as_matrix(), atol=1e-12))
        self.assertTrue(np.allclose(L.quat_to_mat(a.as_quat()), a.as_matrix(), atol=1e-12))
        q = L.mat_to_quat(a.as_matrix())
        self.assertTrue((q[..., 3] >= 0).all())
        self.assertTrue(np.allclose(Rotation.from_quat(q).as_matrix(), a.as_matrix(), atol=1e-12))
        self.assertTrue(np.allclose(L.quat_mul(a.as_quat(), L.quat_conj(a.as_quat()))[..., 3], 1.))

    def test_rotvec_round_trip_in_degrees(self):
        rv = np.array([[30., 0, 0], [0, -45., 0], [10., 20., -30.]])
        q = L.rotvec_deg_to_quat(rv)
        self.assertTrue(np.allclose(L.quat_to_rotvec_deg(q), rv, atol=1e-9))
        self.assertTrue(np.allclose(L.rotvec_deg_to_mat(rv), Rotation.from_rotvec(np.radians(rv)).as_matrix(), atol=1e-12))

    def test_mat_to_quat_handles_every_branch(self):
        for axis in (0, 1, 2):
            for angle in (np.pi - 1e-3, np.pi / 2, 1e-3):
                R = Rotation.from_rotvec(np.eye(3)[axis] * angle).as_matrix()
                self.assertTrue(np.allclose(L.quat_to_mat(L.mat_to_quat(R)), R, atol=1e-9))


class CameraFrameLabels(unittest.TestCase):
    def test_pose_world_to_cam_inverts_with_the_extrinsics(self):
        rng = np.random.default_rng(3)
        T = random_T(rng); pose_w = random_pose(rng)
        pc = L.pose_world_to_cam(pose_w, T)
        # camera -> world: x_w = R x_c + t
        R = T[:3, :3]
        back_p = pc[..., :3] @ R.T + T[:3, 3]
        self.assertTrue(np.allclose(back_p, pose_w[..., :3], atol=1e-9))
        back_R = np.einsum('ij,...jk->...ik', R, L.quat_to_mat(pc[..., 3:]))
        self.assertTrue(np.allclose(back_R, L.quat_to_mat(pose_w[..., 3:]), atol=1e-9))

    def test_identity_camera_changes_nothing(self):
        pose = random_pose(np.random.default_rng(4))
        self.assertTrue(np.allclose(L.pose_world_to_cam(pose, np.eye(4))[..., :3], pose[..., :3]))

    def test_world_vectors_rotate_only(self):
        rng = np.random.default_rng(5)
        T = random_T(rng); v = rng.normal(size=(4, 2, 3))
        out = L.world_vec_to_cam(v, T)
        self.assertTrue(np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(v, axis=-1)))
        self.assertTrue(np.allclose(out @ T[:3, :3].T, v, atol=1e-9))

    def test_per_frame_extrinsics_broadcast(self):
        rng = np.random.default_rng(6)
        pose = random_pose(rng, (6, 2)); Ts = np.stack([random_T(rng) for _ in range(6)])
        out = L.pose_world_to_cam(pose, Ts)
        for t in range(6):
            self.assertTrue(np.allclose(out[t], L.pose_world_to_cam(pose[t], Ts[t])))


class Actions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        T = 9
        self.pose = np.concatenate([np.cumsum(rng.normal(0, 2, (T, 1, 3)), 0), Rotation.from_rotvec(np.cumsum(rng.normal(0, .05, (T, 3)), 0)).as_quat()[:, None]], -1)
        self.grip = rng.uniform(0, 40, (T, 1))
        self.Twc = random_T(rng)

    def test_world_delta_is_the_true_pose_change_and_last_frame_is_zero(self):
        d = L.pose_delta_world(self.pose)
        self.assertTrue(np.allclose(d[:-1, :, :3], np.diff(self.pose[:, :, :3], axis=0)))
        self.assertTrue((d[-1] == 0).all())
        R0 = Rotation.from_quat(self.pose[0, 0, 3:]); R1 = Rotation.from_quat(self.pose[1, 0, 3:])
        self.assertTrue(np.allclose(Rotation.from_rotvec(np.radians(d[0, 0, 3:])).as_matrix(), (R1 * R0.inv()).as_matrix(), atol=1e-9))

    def test_world_actions_have_7_values_per_tool_and_copy_the_gripper_target(self):
        a = L.actions_from_poses(self.pose, self.grip)
        self.assertEqual(a.shape, (9, 7))
        self.assertTrue(np.allclose(a[:-1, 6], self.grip[:-1, 0], atol=1e-4))
        self.assertEqual(float(a[-1, 6]), 0.)

    def test_camera_actions_are_the_world_actions_rotated_into_the_camera(self):
        w = L.actions_from_poses(self.pose, self.grip, dtype=np.float64)
        c = L.actions_from_poses(self.pose, self.grip, self.Twc, dtype=np.float64)
        R_cw = self.Twc[:3, :3].T
        self.assertTrue(np.allclose(c[:, :3], w[:, :3] @ R_cw.T, atol=1e-9))
        self.assertTrue(np.allclose(c[:, 3:6], w[:, 3:6] @ R_cw.T, atol=1e-9))
        self.assertTrue(np.allclose(c[:, 6], w[:, 6]))

    def test_cumulative_replay_of_stored_actions_reproduces_the_trajectory(self):
        a = L.actions_from_poses(self.pose, self.grip, dtype=np.float64)
        p = self.pose[0, 0, :3].copy(); R = Rotation.from_quat(self.pose[0, 0, 3:])
        for t in range(8):
            p = p + a[t, :3]; R = Rotation.from_rotvec(np.radians(a[t, 3:6])) * R
        self.assertTrue(np.allclose(p, self.pose[-1, 0, :3], atol=1e-9))
        self.assertAlmostEqual((R * Rotation.from_quat(self.pose[-1, 0, 3:]).inv()).magnitude(), 0., places=9)


class NoiseFormulas(unittest.TestCase):
    def test_truncation_and_standard_deviation(self):
        x = N.truncated_normal(np.random.default_rng(0), (20000,))
        self.assertLessEqual(float(np.abs(x).max()), N.JITTER_TRUNC_DEG)
        from scipy.stats import truncnorm
        expected = truncnorm(-2, 2, scale=N.JITTER_STD_DEG).std()        # resampling at 2 sigma lowers the realised std to about 0.88 sigma
        self.assertAlmostEqual(float(x.std()), float(expected), delta=.004)

    def test_episode_draw_shapes_ranges_and_dtype(self):
        d = N.draw_episode_noise(np.random.default_rng(1), T=11, n=2, J=6, K=4)
        self.assertEqual(d['noise_joint_offset'].shape, (2, 6)); self.assertEqual(d['noise_joint_jitter'].shape, (11, 2, 6))
        self.assertEqual(d['noise_cam_offset'].shape, (4, 3)); self.assertEqual(d['noise_cam_jitter'].shape, (11, 4, 3))
        self.assertTrue(all(v.dtype == np.float32 for v in d.values()))
        self.assertLessEqual(float(np.abs(d['noise_joint_offset']).max()), N.JOINT_OFFSET_DEG)

    def test_draws_are_deterministic_per_generator_state(self):
        a = N.draw_episode_noise(np.random.default_rng(9), 5, 1, 6, 2); b = N.draw_episode_noise(np.random.default_rng(9), 5, 1, 6, 2)
        self.assertTrue(all(np.array_equal(a[k], b[k]) for k in a))

    def test_zero_joint_change_leaves_the_pose_and_first_order_matches_translation(self):
        rng = np.random.default_rng(2)
        pose = random_pose(rng, (3, 1)); jac = rng.normal(size=(3, 1, 6, 6))
        self.assertTrue(np.allclose(N.perturb_pose_first_order(pose, jac, np.zeros((3, 1, 6)))[..., :3], pose[..., :3]))
        dq = np.radians(rng.normal(0, .3, (3, 1, 6)))
        out = N.perturb_pose_first_order(pose, jac, dq)
        self.assertTrue(np.allclose(out[..., :3] - pose[..., :3], np.einsum('...ij,...j->...i', jac, dq)[..., :3]))
        self.assertTrue(np.allclose(np.linalg.norm(out[..., 3:], axis=-1), 1.))

    def test_camera_noise_rotates_about_the_optical_centre(self):
        T = random_T(np.random.default_rng(3))
        out = N.perturb_camera(T, [.2, -.1, .3], np.zeros((5, 3)))
        self.assertEqual(out.shape, (5, 4, 4))
        self.assertTrue(np.allclose(out[..., :3, 3], T[:3, 3]))
        angle = Rotation.from_matrix(out[0, :3, :3].T @ T[:3, :3]).magnitude()
        self.assertAlmostEqual(float(np.degrees(angle)), float(np.linalg.norm([.2, -.1, .3])), places=6)


if __name__ == '__main__':
    unittest.main()

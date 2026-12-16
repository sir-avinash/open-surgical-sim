"""Pose and action label transforms for the toy dataset (numpy only, no torch/warp/newton).

Conventions (see vantage/docs/dataset.md):
  * pose = [x y z (mm), qx qy qz qw]; world frame = simulator frame, camera frame = OpenCV.
  * `T_wc` (cam_world_from_cam, 4x4) maps camera coordinates to world coordinates.
    With R_wc, t_wc its rotation/translation and R_cw = R_wc^T:
        p_c = R_cw (p_w - t_wc),   R_c = R_cw R_w
  * action at frame t (t < T-1), per tool: [dp (3, mm), dtheta (3, rotvec deg), gripper_target_deg(t)]
        dp      = F (p(t+1) - p(t))
        dtheta  = F rotvec(R(t+1) R(t)^T)          (rotation of the pose change, expressed in the frame)
    with F = I (world) or F = R_cw (camera). The camera is fixed inside an episode so the camera
    action equals the world action rotated by R_cw.  Zeros on the last frame of the episode.
All functions are vectorised and broadcast over leading dimensions.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ quaternion math (xyzw)


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_mul(a, b):
    """Hamilton product a*b, xyzw."""
    ax, ay, az, aw = np.moveaxis(np.asarray(a, np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, np.float64), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def quat_conj(q):
    q = np.asarray(q, np.float64)
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def quat_to_mat(q):
    q = quat_normalize(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    r = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return r.reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(R):
    """Rotation matrix -> unit quaternion xyzw with w >= 0 (Shepperd's method, vectorised)."""
    R = np.asarray(R, np.float64)
    d = lambda i, j: R[..., i, j]
    tr = d(0, 0) + d(1, 1) + d(2, 2)
    cand = np.stack([1 + tr, 1 + d(0, 0) - d(1, 1) - d(2, 2),
                     1 - d(0, 0) + d(1, 1) - d(2, 2), 1 - d(0, 0) - d(1, 1) + d(2, 2)], axis=-1)
    k = np.argmax(cand, axis=-1)
    s = 2 * np.sqrt(np.maximum(np.take_along_axis(cand, k[..., None], -1)[..., 0], 1e-300))
    # (w, x, y, z) for each of the four branches
    br0 = np.stack([s / 4, (d(2, 1) - d(1, 2)) / s, (d(0, 2) - d(2, 0)) / s, (d(1, 0) - d(0, 1)) / s], -1)
    br1 = np.stack([(d(2, 1) - d(1, 2)) / s, s / 4, (d(0, 1) + d(1, 0)) / s, (d(0, 2) + d(2, 0)) / s], -1)
    br2 = np.stack([(d(0, 2) - d(2, 0)) / s, (d(0, 1) + d(1, 0)) / s, s / 4, (d(1, 2) + d(2, 1)) / s], -1)
    br3 = np.stack([(d(1, 0) - d(0, 1)) / s, (d(0, 2) + d(2, 0)) / s, (d(1, 2) + d(2, 1)) / s, s / 4], -1)
    wxyz = np.choose(k[..., None], [br0, br1, br2, br3])
    q = quat_normalize(np.concatenate([wxyz[..., 1:], wxyz[..., :1]], axis=-1))
    return np.where(q[..., 3:] < 0, -q, q)


def quat_to_rotvec_deg(q):
    """Unit quaternion xyzw -> rotation vector in degrees (angle in [0, 180])."""
    q = quat_normalize(q)
    q = np.where(q[..., 3:] < 0, -q, q)
    v, w = q[..., :3], q[..., 3]
    s = np.linalg.norm(v, axis=-1)
    angle = 2 * np.arctan2(s, w)
    small = s < 1e-12
    scale = np.where(small, 2.0 / np.maximum(w, 1e-12), angle / np.where(small, 1.0, s))
    return np.degrees(v * scale[..., None])


def rotvec_deg_to_quat(rv):
    rv = np.radians(np.asarray(rv, np.float64))
    a = np.linalg.norm(rv, axis=-1)
    half = a / 2
    small = a < 1e-12
    k = np.where(small, 0.5, np.sin(half) / np.where(small, 1.0, a))
    return np.concatenate([rv * k[..., None], np.cos(half)[..., None]], axis=-1)


def rotvec_deg_to_mat(rv):
    return quat_to_mat(rotvec_deg_to_quat(rv))


# ------------------------------------------------------------------ camera transforms


def split_T(T):
    T = np.asarray(T, np.float64)
    return T[..., :3, :3], T[..., :3, 3]


def world_to_cam_rotation(T_wc):
    """R_cw (inverse rotation of cam_world_from_cam)."""
    return np.swapaxes(split_T(T_wc)[0], -1, -2)


def _bcast(T_wc, lead_shape):
    """Broadcast (...,4,4) against pose leading dims (..., n): inserts the tool axis."""
    R_cw = world_to_cam_rotation(T_wc)
    t_wc = split_T(T_wc)[1]
    extra = len(lead_shape) - (R_cw.ndim - 2) - 1
    if extra < 0:
        raise ValueError(f"T_wc {np.shape(T_wc)} has too many dims for pose lead shape {lead_shape}")
    sh_R = R_cw.shape[:-2] + (1,) * (extra + 1) + (3, 3)
    sh_t = t_wc.shape[:-1] + (1,) * (extra + 1) + (3,)
    return R_cw.reshape(sh_R), t_wc.reshape(sh_t)


def pose_world_to_cam(pose_w, T_wc):
    """pose_w (..., n, 7) (mm, xyzw); T_wc (4,4) or (...,4,4) matching the leading dims of pose_w
    (a trailing tool axis n is added to T_wc automatically).  Returns (..., n, 7), quaternion w >= 0."""
    pose_w = np.asarray(pose_w, np.float64)
    R_cw, t_wc = _bcast(T_wc, pose_w.shape[:-1])
    p_c = np.einsum('...ij,...j->...i', R_cw, pose_w[..., :3] - t_wc)
    R_c = R_cw @ quat_to_mat(pose_w[..., 3:])
    return np.concatenate([p_c, mat_to_quat(R_c)], axis=-1)


def world_vec_to_cam(v, T_wc):
    """Rotate world-frame direction vectors (..., n, 3) into the camera frame."""
    v = np.asarray(v, np.float64)
    R_cw, _ = _bcast(T_wc, v.shape[:-1])
    return np.einsum('...ij,...j->...i', R_cw, v)


# ------------------------------------------------------------------ actions


def pose_delta_world(pose_w):
    """(T, n, 7) -> (T, n, 6) [dp mm, rotvec deg] of the world-frame pose change t -> t+1; zeros on the last frame."""
    pose_w = np.asarray(pose_w, np.float64)
    out = np.zeros(pose_w.shape[:-1] + (6,), np.float64)
    if pose_w.shape[0] < 2:
        return out
    out[:-1, :, :3] = pose_w[1:, :, :3] - pose_w[:-1, :, :3]
    dq = quat_mul(pose_w[1:, :, 3:], quat_conj(pose_w[:-1, :, 3:]))
    out[:-1, :, 3:] = quat_to_rotvec_deg(dq)
    return out


def actions_from_poses(pose_w, gripper_target, T_wc=None, dtype=np.float32):
    """Action array (T, n*7) float32.  `T_wc=None` -> world frame, else the (fixed) camera frame.
    gripper_target (T, n) degrees is copied at frame t (zero on the last frame). the assembler stores float64: float32 rounding of the
    rotation deltas reaches 1.3e-6 deg."""
    pose_w = np.asarray(pose_w, np.float64)
    T, n = pose_w.shape[:2]
    d = pose_delta_world(pose_w)
    if T_wc is not None:
        d = np.concatenate([world_vec_to_cam(d[..., :3], T_wc), world_vec_to_cam(d[..., 3:], T_wc)], axis=-1)
    act = np.concatenate([d, np.asarray(gripper_target, np.float64)[..., None]], axis=-1)  # (T,n,7)
    act[-1] = 0.0
    return act.reshape(T, n * 7).astype(dtype)

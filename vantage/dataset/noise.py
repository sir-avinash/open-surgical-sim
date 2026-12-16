"""Load-time measurement noise for the toy dataset (numpy only).

Draws (generated once per episode by the generator, stored in the data file; degrees):
  joint offset   (n, J)    uniform in [-0.5, 0.5]
  joint jitter   (T, n, J) N(0, 0.175^2) truncated (resampled) at |x| <= 0.35
  camera offset  (K, 3)    uniform in [-0.5, 0.5]   (rotation vector, camera frame)
  camera jitter  (T, K, 3) N(0, 0.175^2) truncated at 0.35

Formulas applied at load time (`noise=True`); stored clean labels are never modified:
  dq (rad)      = deg2rad(joint_offset[ep] + joint_jitter[t])
  tool pose     : the stored Jacobian J_t (n, 6, J) maps joint rad to [dp (mm), dtheta (deg)] in the WORLD frame
                  p'  = p + (J_t dq)[:3]
                  R'  = Exp(deg2rad((J_t dq)[3:])) R            (left-multiplied world rotation, first order in dq)
  camera        : R_wc' = R_wc Exp(deg2rad(cam_offset[k] + cam_jitter[t, k]))   (rotation about the optical
                  centre, perturbation expressed in the camera frame; the translation is unchanged).  The
                  rendered pixels are NOT re-rendered: the noise models a calibration/pose-estimate error.
  noisy camera-frame tool pose = inverse(noisy T_wc[t]) applied to the noisy world pose.
  action labels stay the clean (true pose change) targets.
"""
from __future__ import annotations

import numpy as np

from . import labels as L

JOINT_OFFSET_DEG = 0.5
JITTER_STD_DEG = 0.175
JITTER_TRUNC_DEG = 0.35


def truncated_normal(rng, shape, std=JITTER_STD_DEG, trunc=JITTER_TRUNC_DEG):
    """N(0, std^2) resampled until |x| <= trunc."""
    x = rng.normal(0.0, std, size=shape)
    bad = np.abs(x) > trunc
    while bad.any():
        x[bad] = rng.normal(0.0, std, size=int(bad.sum()))
        bad = np.abs(x) > trunc
    return x


def draw_episode_noise(rng, T, n, J, K):
    """Return the four stored draws for one episode (float32, degrees)."""
    return dict(
        noise_joint_offset=rng.uniform(-JOINT_OFFSET_DEG, JOINT_OFFSET_DEG, (n, J)).astype(np.float32),
        noise_joint_jitter=truncated_normal(rng, (T, n, J)).astype(np.float32),
        noise_cam_offset=rng.uniform(-JOINT_OFFSET_DEG, JOINT_OFFSET_DEG, (K, 3)).astype(np.float32),
        noise_cam_jitter=truncated_normal(rng, (T, K, 3)).astype(np.float32),
    )


def joint_delta_rad(joint_offset, joint_jitter):
    """offset (n,J) + jitter (..., n, J) -> radians."""
    return np.radians(np.asarray(joint_offset, np.float64) + np.asarray(joint_jitter, np.float64))


def perturb_pose_first_order(pose_w, jac, dq_rad):
    """pose_w (..., n, 7), jac (..., n, 6, J) [mm/rad, deg/rad], dq_rad (..., n, J) -> noisy pose (..., n, 7)."""
    d = np.einsum('...ij,...j->...i', np.asarray(jac, np.float64), np.asarray(dq_rad, np.float64))
    pose_w = np.asarray(pose_w, np.float64)
    p = pose_w[..., :3] + d[..., :3]
    q = L.quat_mul(L.rotvec_deg_to_quat(d[..., 3:]), pose_w[..., 3:])
    q = L.quat_normalize(q)
    q = np.where(q[..., 3:] < 0, -q, q)
    return np.concatenate([p, q], axis=-1)


def perturb_camera(T_wc, cam_offset_deg, cam_jitter_deg):
    """T_wc (4,4) fixed camera, offset (3,), jitter (C,3) -> noisy extrinsics (C,4,4)."""
    T_wc = np.asarray(T_wc, np.float64)
    rv = np.asarray(cam_offset_deg, np.float64) + np.asarray(cam_jitter_deg, np.float64)
    R = T_wc[:3, :3] @ L.rotvec_deg_to_mat(rv)
    out = np.broadcast_to(T_wc, R.shape[:-2] + (4, 4)).copy()
    out[..., :3, :3] = R
    return out

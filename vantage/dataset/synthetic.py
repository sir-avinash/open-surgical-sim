"""Seeded synthetic episode writer producing exactly the generator's per-episode npz contract
(see `python -m vantage assemble`).  Used to test storage + loader without physics.

Kinematics: every tool is a 6-revolute serial chain (axes z,y,y,x,y,z; links along local z) with analytic FK
and an analytic geometric Jacobian, so the load-time first-order noise can be compared with the exact pose.
Pixel content: smooth gradient + low amplitude noise; the first two pixels of every frame carry a signature
(camera, episode, task, t) that the validation uses to prove the loader returned the intended frame.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import labels as L
from . import noise as N

SYNTH_TASKS = {'SynthOne': dict(task_id=0, n=1, K=4), 'SynthTwo': dict(task_id=1, n=2, K=10)}
J = 6
IMG = 256
AXES = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float64)
LINKS_MM = np.array([[0, 0, 60], [0, 0, 120], [0, 0, 100], [0, 0, 40], [0, 0, 30], [0, 0, 20]], np.float64)
REACH_MM = float(np.linalg.norm(LINKS_MM, axis=-1).sum())
TOOL_BASE_MM = np.array([[-80.0, 0.0, 0.0], [80.0, 0.0, 0.0]])
HELDOUT_DESCRIPTORS = np.array([[150.0, 35.0, 450.0, 45.0], [-150.0, 50.0, 380.0, 55.0],
                                [180.0, 25.0, 520.0, 40.0]])  # az, el, dist, vfov (farthest-point stand-in)
LENGTH_A = [15, 22, 30, 45, 49, 60, 70, 100, 120, 150]  # oracle actions; T = 2A+1 frames (31..301)


def _rot_axis(axis, q):
    """Rotation matrices (..., 3, 3) about the unit `axis` by angles q (...)."""
    a = np.asarray(axis, np.float64)
    K_ = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(q)[..., None, None], np.cos(q)[..., None, None]
    return np.eye(3) + s * K_ + (1 - c) * (K_ @ K_)


def fk(q, tool=0):
    """q (..., 6) rad -> pose (..., 7) [mm, xyzw]  and Jacobian (..., 6, 6) [mm/rad ; deg/rad] (world frame)."""
    q = np.asarray(q, np.float64)
    lead = q.shape[:-1]
    R = np.broadcast_to(np.eye(3), lead + (3, 3)).copy()
    p = np.broadcast_to(TOOL_BASE_MM[tool], lead + (3,)).copy()
    axes_w, origins = [], []
    for i in range(J):
        axes_w.append(np.einsum('...ij,j->...i', R, AXES[i]))
        origins.append(p.copy())
        R = R @ _rot_axis(AXES[i], q[..., i])
        p = p + np.einsum('...ij,j->...i', R, LINKS_MM[i])
    jac = np.zeros(lead + (6, J))
    for i in range(J):
        jac[..., :3, i] = np.cross(axes_w[i], p - origins[i])
        jac[..., 3:, i] = np.degrees(axes_w[i])
    return np.concatenate([p, L.mat_to_quat(R)], axis=-1), jac


def camera_from_descriptor(az, el, dist, vfov, target):
    """OpenCV camera looking at `target` (mm). Returns (K 3x3, T_wc 4x4)."""
    az, el = np.radians(az), np.radians(el)
    eye = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, down, fwd], axis=1)
    T[:3, 3] = eye
    f = IMG / 2 / np.tan(np.radians(vfov) / 2)
    return np.array([[f, 0, IMG / 2], [0, f, IMG / 2], [0, 0, 1.0]]), T


def _smooth(rng, T, dims, amp):
    """Sum of three slow sinusoids (0.03-0.15 Hz at 10 Hz sampling), total amplitude <= amp."""
    t = np.arange(T)[:, None] * 0.1
    out = np.zeros((T, dims))
    for _ in range(3):
        out += (amp / 3) * rng.uniform(-1, 1, (1, dims)) * np.sin(2 * np.pi * (rng.uniform(0.03, 0.15) * t + rng.uniform(0, 1)))
    return out


def make_episode(task, eid, seed, split, A, with_eval=False):
    """Return dict of npz arrays (the generator contract)."""
    spec = SYNTH_TASKS[task]
    n, K, T = spec['n'], spec['K'], 2 * A + 1
    rng = np.random.default_rng([seed, spec['task_id'], eid])
    q0 = rng.uniform(-0.4, 0.4, (n, J))
    q = np.stack([q0[i][None] + _smooth(rng, T, J, 0.3) for i in range(n)], axis=1)  # (T,n,J)
    pose = np.empty((T, n, 7))
    jac = np.empty((T, n, 6, J))
    for i in range(n):
        pose[:, i], jac[:, i] = fk(q[:, i], i)
    tgt = np.clip(30 + 25 * _smooth(rng, T, n, 1.0) + 10 * rng.uniform(-1, 1, (1, n)), 0, 60)
    gt = tgt.copy()
    gt[-1] = gt[-2]
    gs = np.empty_like(gt)
    gs[0] = gt[0]
    for t in range(1, T):
        gs[t] = gs[t - 1] + 0.5 * (gt[t - 1] - gs[t - 1])
    adim = 5 * n
    steps = rng.uniform(-1, 1, (A + 1, adim))
    aexec = np.repeat(steps, 2, axis=0)[:T].astype(np.float32)
    aexec[-1] = 0
    succ_t = int(rng.integers(T // 2, T)) if rng.random() < 0.6 else -1
    success = np.zeros(T, bool)
    if succ_t >= 0:
        success[succ_t:] = True
    # cameras
    target = pose[0, :, :3].mean(0)
    if K >= 10:  # like the real dataset: the last two slots are the held-out set
        held = np.arange(K) >= K - 2
    else:  # random held-out slots (exercises that the loader uses cam_heldout, not slot numbers)
        held = rng.random(K) < 0.3
        held[rng.integers(K)] = False  # at least one regular camera
        while held.sum() > len(HELDOUT_DESCRIPTORS):
            held[rng.choice(np.flatnonzero(held))] = False
    desc, Ks, Ts = np.zeros((K, 6), np.float32), np.zeros((K, 3, 3)), np.zeros((K, 4, 4))
    hd_choice = rng.permutation(len(HELDOUT_DESCRIPTORS))  # distinct held-out descriptors inside one episode
    hd_i = 0
    for k in range(K):
        if held[k]:
            az, el, dist, vfov = HELDOUT_DESCRIPTORS[hd_choice[hd_i % len(hd_choice)]]
            hd_i += 1
        else:
            az, el, dist, vfov = rng.uniform(-90, 90), rng.uniform(15, 60), rng.uniform(300, 600), rng.uniform(35, 60)
        Ks[k], Ts[k] = camera_from_descriptor(az, el, dist, vfov, target)
        desc[k] = [az, el, dist, vfov, az - 0.0, float(held[k])]
    # pixels with a (camera, episode, task, t) signature
    base = np.linspace(0, 200, IMG, dtype=np.uint8)
    pixels = np.empty((K, T, IMG, IMG, 3), np.uint8)
    for k in range(K):
        pixels[k] = (base[None, None, :, None] // 2 + base[None, :, None, None] // 2
                     + 8 * k + rng.integers(0, 32, (T, IMG, IMG, 3), dtype=np.uint8))
        tt = np.arange(T)
        pixels[k, :, 0, 0] = np.stack([np.full(T, k), np.full(T, eid % 256), np.full(T, spec['task_id'])], 1)
        pixels[k, :, 0, 1] = np.stack([tt & 255, tt >> 8, np.full(T, 255)], 1)
    noise = N.draw_episode_noise(rng, T, n, J, K)
    out = dict(
        pixels=pixels, tool_pose_world=pose, gripper_state=gs.astype(np.float32), gripper_target=gt.astype(np.float32),
        success=success, action_exec=aexec, tool_joints=q.astype(np.float32), tool_jac=jac.astype(np.float32),
        cam_intrinsics=Ks, cam_world_from_cam=Ts, cam_descriptor=desc, cam_heldout=held, **noise)
    meta = dict(task=task, task_id=spec['task_id'], seed=int(seed * 1000 + eid), scale=5.0,
                causality_flag='SYNTHETIC(none)', oracle='SyntheticOracle', success_strict=bool(succ_t >= 0 and rng.random() < 0.8),
                success_first_t=succ_t, split=int(split), rand=dict(light=float(rng.uniform()), color=rng.uniform(size=3).tolist()),
                meta=dict(physics_seed=int(rng.integers(1 << 30)), note='synthetic'))
    out['meta_json'] = np.array(json.dumps(meta))
    if with_eval:
        d = rng.uniform(100, 600, (K, T, IMG, IMG)).astype(np.float16)
        d[:, :, :4, :4] = np.inf
        out['depth'] = d
        out['obj_pos_world'] = rng.uniform(-50, 50, (T, 2, 3))
        out['obj_names'] = np.array(['obj_a', 'obj_b'])
    return out


def write_synthetic_dataset(root, n_eps=10, seed=0, tasks=None):
    """Write root/{task}/ep{eid:03d}.npz; returns {task: dir}.  Splits: ~60/20/20 with >=1 test episode."""
    tasks = tasks or list(SYNTH_TASKS)
    dirs = {}
    for task in tasks:
        d = os.path.join(root, task)
        os.makedirs(d, exist_ok=True)
        rng = np.random.default_rng([seed, 99, SYNTH_TASKS[task]['task_id']])
        lengths = rng.permutation(np.resize(LENGTH_A, n_eps))
        splits = rng.permutation(np.resize([0, 0, 0, 0, 0, 0, 1, 1, 2, 2], n_eps))
        for eid in range(n_eps):
            ep = make_episode(task, eid, seed, int(splits[eid]), int(lengths[eid]), with_eval=bool(splits[eid] == 2))
            tmp = os.path.join(d, f'.ep{eid:03d}.tmp.npz')
            np.savez(tmp, **ep)
            os.replace(tmp, os.path.join(d, f'ep{eid:03d}.npz'))
        dirs[task] = d
    return dirs

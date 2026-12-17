#!/usr/bin/env python
"""Format validation F1-F12 for a dataset (storage + loader), thresholds as listed in docs/dataset.md.

  python -m vantage validate --dataset-dir DS [--episodes-dir EPS] [--out JSON] [--skip-bench] [--synthetic]
    DS   : output dir of `python -m vantage assemble` (h5, index.parquet, splits.json, decomp/)
    EPS  : root with <task>/ep*.npz (generator output); enables F1.  Without it F1 is reported as skipped.
`--synthetic` marks a dataset written by `python -m vantage synthetic` and enables the analytic-kinematics part of F9 (skipped on real data).
Needs torch (the loader). F5 benchmarks the loader in worker subprocesses and takes minutes; `--skip-bench` leaves it out.
"""
import argparse
import glob
import importlib
import itertools
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time

import numpy as np

def load_modules():
    return {m: importlib.import_module(f'vantage.dataset.{m}') for m in ('labels', 'noise', 'loader', 'synthetic')}


def ang_deg(qa, qb):
    from scipy.spatial.transform import Rotation as R
    return np.degrees((R.from_quat(qa).inv() * R.from_quat(qb)).magnitude())


def rv_diff_deg(rva, rvb):
    from scipy.spatial.transform import Rotation as R
    return np.degrees((R.from_rotvec(np.radians(rva)).inv() * R.from_rotvec(np.radians(rvb))).magnitude())


class DS:
    """Independent direct h5 access for the checks (not through the loader)."""

    def __init__(self, d):
        import h5py
        self.dir = d
        self.tasks = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(d, '*.h5')) if not p.endswith('_eval.h5'))
        self.h5 = {t: h5py.File(os.path.join(d, f'{t}.h5'), 'r') for t in self.tasks}

    def K(self, t):
        return int(self.h5[t].attrs['n_cams'])

    def n(self, t):
        return int(self.h5[t].attrs['n_tools'])


# ------------------------------------------------------------------------------------------------ checks


def f1(ds, eps_dir, M):
    if not eps_dir:
        return dict(status='skipped', reason='no --episodes-dir given', **{'pass': None})
    bad, n_ep, n_pix = [], 0, 0
    world = ['tool_pose_world', 'gripper_state', 'gripper_target', 'success', 'noise_joint_offset', 'noise_joint_jitter',
             'noise_cam_offset', 'noise_cam_jitter', 'tool_joints', 'tool_jac', 'cam_intrinsics', 'cam_world_from_cam',
             'cam_descriptor', 'cam_heldout', 'action_exec']
    per_frame = {'tool_pose_world', 'gripper_state', 'gripper_target', 'success', 'noise_joint_jitter', 'noise_cam_jitter',
                 'tool_joints', 'tool_jac', 'action_exec'}
    for t in ds.tasks:
        f = ds.h5[t]
        files = sorted(glob.glob(os.path.join(eps_dir, t, 'ep*.npz')))
        if len(files) != f['ep_len'].shape[0]:
            bad.append(f'{t}: {len(files)} npz vs {f["ep_len"].shape[0]} episodes')
            continue
        for e, p in enumerate(files):
            z = np.load(p)
            off, T = int(f['ep_offset'][e]), int(f['ep_len'][e])
            n_ep += 1
            for k in range(ds.K(t)):
                n_pix += 1
                if not np.array_equal(f[f'pixels_cam{k}'][off:off + T], z['pixels'][k]):
                    bad.append(f'{t} ep{e} pixels cam{k}')
            for key in world:
                h = f[key][off:off + T] if key in per_frame else f[key][e]
                if not np.array_equal(h, z[key]) or h.dtype != z[key].dtype:
                    bad.append(f'{t} ep{e} {key}')
            meta = json.loads(str(z['meta_json']))
            if int(f['ep_split'][e]) != meta['split'] or int(f['ep_seed'][e]) != meta['seed'] or ('ep_target_ring' in f and int(f['ep_target_ring'][e]) != int(meta.get('target_ring', -1))):
                bad.append(f'{t} ep{e} meta')
    return {'pass': not bad, 'episodes': n_ep, 'pixel_columns_compared': n_pix, 'mismatches': bad[:20], 'n_mismatches': len(bad)}


def f2(ds, M):
    from scipy.spatial.transform import Rotation as R
    th = dict(pos=1e-6, rot=1e-6, cum64=1e-6, cum32=1e-4)
    worst = dict(cam_pose_pos=0, cam_pose_rot=0, act_cam_pos=0, act_cam_rot=0, act_world_pos=0, act_world_rot=0, grip=0,
                 cum64_world=0, cum64_cam=0, cum32_world=0, cum32_cam=0)
    L = M['labels']
    for t in ds.tasks:
        f = ds.h5[t]
        n, K = ds.n(t), ds.K(t)
        for e in range(f['ep_len'].shape[0]):
            off, T = int(f['ep_offset'][e]), int(f['ep_len'][e])
            sl = slice(off, off + T)
            pw = f['tool_pose_world'][sl]
            aw = f['action_world'][sl].reshape(T, n, 7)
            gt = f['gripper_target'][sl]
            # world actions independently with scipy
            for i in range(n):
                Rw = R.from_quat(pw[:, i, 3:])
                rv = np.degrees((Rw[1:] * Rw[:-1].inv()).as_rotvec())
                worst['act_world_pos'] = max(worst['act_world_pos'], np.abs(aw[:-1, i, :3] - (pw[1:, i, :3] - pw[:-1, i, :3])).max())
                worst['act_world_rot'] = max(worst['act_world_rot'], rv_diff_deg(aw[:-1, i, 3:6].astype(np.float64), rv).max())
                worst['grip'] = max(worst['grip'], np.abs(aw[:-1, i, 6] - gt[:-1, i]).max(), np.abs(aw[-1]).max())
                # cumulative: stored float32 and float64 recompute
                cum = pw[0, i, :3] + np.cumsum(aw[:-1, i, :3].astype(np.float64), axis=0)
                worst['cum32_world'] = max(worst['cum32_world'], np.abs(cum - pw[1:, i, :3]).max())
                d64 = L.pose_delta_world(pw)[:-1, i, :3]
                worst['cum64_world'] = max(worst['cum64_world'], np.abs(pw[0, i, :3] + np.cumsum(d64, axis=0) - pw[1:, i, :3]).max())
            for k in range(K):
                Tw = f['cam_world_from_cam'][e, k]
                Tinv = np.linalg.inv(Tw)                              # 4x4 homogeneous inverse
                H = np.concatenate([pw[..., :3], np.ones(pw.shape[:-1] + (1,))], -1)
                pc = np.einsum('ij,tnj->tni', Tinv, H)[..., :3]
                Rc = np.einsum('ij,tnjk->tnik', Tinv[:3, :3], R.from_quat(pw[..., 3:].reshape(-1, 4)).as_matrix().reshape(T, n, 3, 3))
                sp = f[f'tool_pose_cam{k}'][sl]
                worst['cam_pose_pos'] = max(worst['cam_pose_pos'], np.abs(sp[..., :3] - pc).max())
                for i in range(n):
                    qi = R.from_matrix(Rc[:, i]).as_quat()
                    worst['cam_pose_rot'] = max(worst['cam_pose_rot'], ang_deg(sp[:, i, 3:], qi).max())
                    Rci = R.from_matrix(Rc[:, i])
                    rv = np.degrees((Rci[1:] * Rci[:-1].inv()).as_rotvec())
                    ac = f[f'action_cam{k}'][sl].reshape(T, n, 7)
                    worst['act_cam_pos'] = max(worst['act_cam_pos'], np.abs(ac[:-1, i, :3] - (pc[1:, i] - pc[:-1, i])).max())
                    worst['act_cam_rot'] = max(worst['act_cam_rot'], rv_diff_deg(ac[:-1, i, 3:6].astype(np.float64), rv).max())
                    worst['grip'] = max(worst['grip'], np.abs(ac[:-1, i, 6] - gt[:-1, i]).max(), np.abs(ac[-1]).max())
                    cum = pc[0, i] + np.cumsum(ac[:-1, i, :3].astype(np.float64), axis=0)
                    worst['cum32_cam'] = max(worst['cum32_cam'], np.abs(cum - pc[1:, i]).max())
                    # float64 camera replay: R_cw applied to float64 world deltas
                    d64 = (Tinv[:3, :3] @ L.pose_delta_world(pw)[:-1, i, :3].T).T
                    worst['cum64_cam'] = max(worst['cum64_cam'], np.abs(pc[0, i] + np.cumsum(d64, axis=0) - pc[1:, i]).max())
    ok = (worst['cam_pose_pos'] <= th['pos'] and worst['cam_pose_rot'] <= th['rot'] and worst['act_cam_pos'] <= th['pos']
          and worst['act_cam_rot'] <= th['rot'] and worst['act_world_pos'] <= th['pos'] and worst['act_world_rot'] <= th['rot']
          and worst['cum64_world'] <= th['cum64'] and worst['cum64_cam'] <= th['cum64']
          and worst['cum32_world'] <= th['cum32'] and worst['cum32_cam'] <= th['cum32'] and worst['grip'] == 0)
    return {'pass': bool(ok), 'worst': {k: float(v) for k, v in worst.items()}, 'thresholds_used': th}


def expected_ctx(t, C, stride):
    raw = [t - stride * (C - 1 - i) for i in range(C)]
    return [max(r, 0) for r in raw], [r < 0 for r in raw]


def f3(ds, M, source_dir):
    V = M['loader'].VantageDataset
    viol, n_checked = [], 0
    for W in (10, 50, 100):
        for stride in (1, 2):
            v = V(ds.dir, split='all', W=W, context=4, context_stride=stride, views=1, require_full=False, load_pixels=False)
            for ti, t in enumerate(v.task_names):
                f = ds.h5[t]
                for e in range(f['ep_len'].shape[0]):
                    Lh = int(f['ep_len'][e])
                    for tt in range(Lh - 1):
                        it = v.get((ti, e, (0,), tt))
                        n_checked += 1
                        nv = min(W, Lh - 1 - tt)
                        av, fv = it['action_valid'].numpy(), it['future_valid'].numpy()
                        ft = it['future_t'].numpy()
                        ok = av.sum() == nv and fv.sum() == nv and (av == fv).all()
                        ok &= np.array_equal(ft[:nv], tt + 1 + np.arange(nv)) and (ft[nv:] == Lh - 1).all()
                        for key in ('action_cam', 'action_cam_raw', 'action_world', 'action_world_norm'):
                            a = it[key].numpy()
                            ok &= not np.any(a[~av] != 0)
                        ct, cp = expected_ctx(tt, 4, stride)
                        ok &= it['context_t'].tolist() == ct and it['context_pad'].tolist() == cp
                        if not ok:
                            viol.append((W, stride, t, e, tt))
    return dict(**{'pass': not viol}, starts_checked=n_checked, violations=len(viol), first_violations=viol[:5], windows=[10, 50, 100], strides=[1, 2])


def f3_pixels(ds, M, rng, n_items=300):
    """Pixel-level clamping/padding on sampled starts (incl. near-end starts), both sources."""
    V = M['loader'].VantageDataset
    viol, checked = [], 0
    for source in ('decomp', 'h5'):
        n = n_items if source == 'decomp' else 40
        for W in (10, 50, 100):
            v = V(ds.dir, split='all', W=W, context=4, views=1, require_full=False, source=source, decomp_dir=os.path.join(ds.dir, 'decomp'))
            for _ in range(n // 3):
                ti = int(rng.integers(len(v.task_names)))
                task = v.task_names[ti]
                f = ds.h5[task]
                e = int(rng.integers(f['ep_len'].shape[0]))
                Lh = int(f['ep_len'][e]); off = int(f['ep_offset'][e])
                tt = int(rng.integers(Lh - 1)) if rng.random() < 0.5 else int(rng.integers(max(Lh - 1 - W - 3, 0), Lh - 1))
                k = int(rng.integers(ds.K(task)))
                it = v.get((ti, e, (k,), tt))
                ct, _ = expected_ctx(tt, 4, 1)
                ft = np.minimum(tt + 1 + np.arange(W), Lh - 1)
                col = f[f'pixels_cam{k}']
                exp_c = np.stack([col[off + i] for i in ct]).transpose(0, 3, 1, 2)
                exp_f = np.stack([col[off + i] for i in ft]).transpose(0, 3, 1, 2)
                checked += 1
                if not (np.array_equal(it['context'].numpy(), exp_c) and np.array_equal(it['future'].numpy(), exp_f)):
                    viol.append((source, W, task, e, tt, k))

    return dict(items_checked=checked, violations=len(viol), first=viol[:5], **{'pass': not viol})


def f4(ds, M, rng, n_groups=1000):
    V = M['loader'].VantageDataset
    g = V(ds.dir, split='all', W=10, context=4, views=4, require_full=True, source='decomp', decomp_dir=os.path.join(ds.dir, 'decomp'))
    s = V(ds.dir, split='all', W=10, context=4, views=1, require_full=True, source='decomp', decomp_dir=os.path.join(ds.dir, 'decomp'))
    viol = []
    world_keys = ['tool_pose_world', 'action_world', 'timestamps', 'progress', 'gripper_state', 'future_valid', 'action_valid', 'action_world_norm']
    for i in range(n_groups):
        key = g.draw_key(rng)
        ti, e, cams, t = key
        gi = g.get(key)
        singles = [s.get((ti, e, (c,), t)) for c in cams]
        bad = False
        for m, si in enumerate(singles):
            for wk in world_keys:
                bad |= not torch_eq(gi[wk], si[wk])
            for ck in ('context', 'future', 'tool_pose_cam', 'action_cam', 'intrinsics', 'cam_world_from_cam', 'cam_descriptor'):
                bad |= not torch_eq(gi[ck][m], si[ck])
        for a, b in itertools.combinations(range(len(cams)), 2):
            bad |= torch_eq(gi['context'][a], gi['context'][b])
            bad |= torch_eq(gi['intrinsics'][a], gi['intrinsics'][b])
            bad |= torch_eq(gi['cam_world_from_cam'][a], gi['cam_world_from_cam'][b])
        if bad:
            viol.append(key)
    return {'pass': not viol, 'groups': n_groups, 'violations': len(viol), 'first': viol[:3]}


def torch_eq(a, b):
    import torch
    return a.shape == b.shape and bool(torch.equal(a, b))


# ---------------------------------------------------------------------------------------- F5 throughput


def bench_worker(cfg):
    """Runs in a fresh process: one config -> prints a JSON line."""
    import psutil
    import torch
    M = load_modules()
    V, KS = M['loader'].VantageDataset, M['loader'].KeySampler
    ds = V(cfg['dir'], split=cfg['split'], W=cfg['W'], context=4, views=cfg['views'], source=cfg['source'],
           decomp_dir=os.path.join(cfg['dir'], 'decomp'), seed=0)
    nb, B, nw = cfg['batches'] + 1, 32, cfg['workers']
    if cfg.get('collate') == 'stream':
        dl = M['loader'].make_loader(ds, B, nb * B, seed=1, num_workers=nw, prefetch_factor=1)
    else:
        dl = torch.utils.data.DataLoader(ds, batch_size=B, sampler=KS(ds, nb * B, seed=1), num_workers=nw,
                                         prefetch_factor=1 if nw else None, persistent_workers=False)
    proc = psutil.Process()
    peak = dict(main=0, worker=0)
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                peak['main'] = max(peak['main'], proc.memory_info().rss)
                for c in proc.children(recursive=True):
                    peak['worker'] = max(peak['worker'], c.memory_info().rss)
            except psutil.Error:
                pass
            time.sleep(0.2)
    th = threading.Thread(target=sample, daemon=True); th.start()
    t0, n_done, t_start, payload = time.time(), 0, None, 0
    for i, b in enumerate(dl):
        if i == 0:
            t_start = time.time()      # first batch = warm-up (worker start-up, first page faults)
        else:
            n_done += b['context'].shape[0]
        payload = sum(v.numel() * v.element_size() for v in b.values() if torch.is_tensor(v))
    dt = time.time() - t_start
    stop.set(); th.join()
    print('BENCH ' + json.dumps(dict(cfg, samples_per_s=n_done / dt if n_done else None, timed_samples=n_done, seconds=dt,
                                      main_rss_gb=peak['main'] / 2**30, worker_rss_gb=peak['worker'] / 2**30 if nw else None, batch_payload_gb=payload / 2**30,
                                      ru_maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)))


def f5(ds, args):
    res, th = [], dict(sps=150, rss=1.5)
    for W, views, source, collate in itertools.product((10, 50), (1, 4), ('decomp', 'h5'), ('default', 'stream')):
        if source == 'h5' and collate == 'stream': continue
        batches = {(10, 1): 10, (50, 1): 4, (10, 4): 4, (50, 4): 2}[(W, views)]
        if args.bench_batches_scale != 1:
            batches = max(2, int(batches * args.bench_batches_scale))
        for nw in (0, 2, 4, 8):
            cfg = dict(dir=ds.dir, W=W, views=views, source=source, collate=collate, workers=nw, batches=batches, split='train' if views == 1 else 'all')
            cmd = [sys.executable, '-m', 'vantage.scripts.validate_toy_format', '--bench-worker', json.dumps(cfg)]
            t0 = time.time()
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.bench_timeout,
                                     env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)))
                line = [l for l in out.stdout.splitlines() if l.startswith('BENCH ')]
                r = json.loads(line[0][6:]) if line else dict(cfg, error=out.stderr[-400:])
            except subprocess.TimeoutExpired:
                r = dict(cfg, error=f'timeout {args.bench_timeout}s')
            r['wall_s'] = time.time() - t0
            res.append(r)
            print('[F5]', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ('W', 'views', 'source', 'workers', 'samples_per_s', 'main_rss_gb', 'worker_rss_gb', 'error')}, flush=True)
    def crit(collate):
        sel = [r for r in res if r['source'] == 'decomp' and r['collate'] == collate and r.get('worker_rss_gb')]
        key = [r for r in res if r['W'] == 10 and r['views'] == 1 and r['source'] == 'decomp' and r['workers'] == 4 and r['collate'] == collate]
        sps4 = key[0].get('samples_per_s') if key else None
        return dict(samples_per_s_w4_single_W10=sps4, expectation_samples_per_s_met=bool(sps4 is not None and sps4 >= th['sps']),
                    max_worker_rss_gb=max(r['worker_rss_gb'] for r in sel) if sel else None,
                    registered_rss_met=bool(sel) and max(r['worker_rss_gb'] for r in sel) < th['rss'],
                    max_worker_rss_minus_payload_gb=max(r['worker_rss_gb'] - r['batch_payload_gb'] for r in sel) if sel else None,
                    amended_A12_rss_minus_payload_met=bool(sel) and max(r['worker_rss_gb'] - r['batch_payload_gb'] for r in sel) < th['rss'])
    c_def, c_str = crit('default'), crit('stream')
    return {'pass': bool(c_str['expectation_samples_per_s_met'] and c_str['registered_rss_met']), 'registered_expectation_only': True,
            'default_loader': c_def, 'streaming_loader': c_str,
            'rss_note': 'registered criterion: peak worker RSS < 1.5 GiB; amended A12: RSS minus the batch payload the worker must produce < 1.5 GiB (a 4-view W=50 batch of 32 is 1.27 GiB by itself)',
            'dataset_note': 'real renders',
            'configs': res}


# ------------------------------------------------------------------------------------------------ F6..F12


def f6(ds, M):
    import torch
    L = M['loader']
    out, viol = {}, []
    try:
        lw = L._import_lewam()
    except RuntimeError as exc:
        return {'pass': None, 'status': f'skipped: {exc}'}
    task = ds.tasks[0]
    f = ds.h5[task]
    h5p = os.path.join(ds.dir, f'{task}.h5')
    alias_ok = np.array_equal(f['action'][:], f['action_cam0'][:])
    ra, (mean, std) = lw.read_actions(h5p)
    for source in ('decomp', 'h5'):
        for cam in (0, 1):
            fs, hl, hs, na, ns = 2, 4, 2, 10, 5
            td = L.to_trajectory_dataset(ds.dir, task, camera=cam, split='train', history_len=hl, history_stride=hs, num_actions=na,
                                         num_states=ns, frameskip=fs, source=source, goal_type='none')
            dl = torch.utils.data.DataLoader(td, batch_size=8, shuffle=False, num_workers=2)
            hist, hpad, atar, aval, nstate, nvalid, goal, hn = next(iter(dl))
            shape_ok = (hist.shape == (8, hl, 3, 256, 256) and hist.dtype == torch.uint8 and atar.shape == (8, na, 7 * ds.n(task))
                        and nstate.shape == (8, ns, 3, 256, 256) and nstate.dtype == torch.uint8)
            starts, eps_s, ftt = lw.get_start_indices(h5p, fs, 'last')
            pos = td.possible_starts[:8].numpy()
            m_ok = True
            for b, p in enumerate(pos):
                fstart, estart, ft = int(starts[p]), int(eps_s[p]), int(ftt[p])
                exp_pad = [(fstart - hs * (hl - 1 - j)) < estart for j in range(hl)]
                exp_valid = np.arange(na) < ft
                m_ok &= hpad[b].tolist() == exp_pad and aval[b].numpy().astype(bool).tolist() == exp_valid.tolist()
                m_ok &= nvalid[b].numpy().astype(bool).tolist() == [(q * fs) <= ft for q in range(1, ns + 1)]
            # value check: de-normalise against full-column stats
            col = torch.from_numpy(f[f'action_cam{cam}'][:])
            mu, sd = col.mean(0), col.std(0); sd[sd == 0] = 1
            vmax = 0.0
            for b, p in enumerate(pos):
                fstart, ft = int(starts[p]), int(ftt[p])
                nv = min(na, ft)
                rec = atar[b, :nv] * sd + mu
                vmax = max(vmax, float((rec - col[fstart:fstart + nv]).abs().max())) if nv else vmax
            # episode / camera restriction: no possible start in a held-out camera episode
            held = f['cam_heldout'][:][:, cam]
            ep_off = f['ep_offset'][:]
            ep_of = np.searchsorted(ep_off, starts[td.possible_starts].numpy(), side='right') - 1
            r_ok = (not held[ep_of].any()) and (f['ep_split'][:][ep_of] == 0).all()
            out[f'{source}_cam{cam}'] = dict(shapes_ok=bool(shape_ok), masks_ok=bool(m_ok), restriction_ok=bool(r_ok),
                                             denorm_max_abs_err=vmax, n_starts=len(td))
            if not (shape_ok and m_ok and r_ok and vmax < 0.1):
                viol.append(f'{source}_cam{cam}')
    return {'pass': not viol and alias_ok, 'action_alias_equals_action_cam0': bool(alias_ok),
            'lewam_read_actions_rows': int(ra.shape[0]), 'cases': out, 'violations': viol,
            'denorm_note': 'actions are stored half precision by lewam.read_actions-style z-scoring; values checked < 0.1 abs'}


def f7(ds, rng):
    viol, info = [], {}
    for t in ds.tasks:
        f = ds.h5[t]
        meta = json.load(open(os.path.join(ds.dir, 'decomp', t, 'meta.json')))
        N = f['ep_len'][:].sum()
        for k in range(ds.K(t)):
            col = f'pixels_cam{k}'
            mm = np.load(os.path.join(ds.dir, 'decomp', t, f'{col}.npy'), mmap_mode='r')
            if list(mm.shape) != meta['views'][col] or mm.shape != (N, 3, 256, 256):
                viol.append(f'{t} {col} shape {mm.shape} vs meta {meta["views"][col]}')
            rows = rng.choice(N, min(200, N), replace=False)      # a dataset of one short episode has fewer than 200 frames
            for r in rows:
                if not np.array_equal(mm[r], f[col][int(r)].transpose(2, 0, 1)):
                    viol.append(f'{t} {col} row {r}')
        info[t] = dict(columns=ds.K(t), N=int(N))
    return {'pass': not viol, 'violations': viol[:10], 'n_violations': len(viol), 'frames_per_camera': 200, 'tasks': info}


def f8(ds):
    import pandas as pd
    df = pd.read_parquet(os.path.join(ds.dir, 'index.parquet'))
    viol, exp_rows = [], []
    for t in ds.tasks:
        f = ds.h5[t]
        K = ds.K(t)
        el, eo, sp, ho = f['ep_len'][:], f['ep_offset'][:], f['ep_split'][:], f['cam_heldout'][:]
        for e in range(len(el)):
            for k in range(K):
                for tt in range(int(el[e]) - 1):
                    nf = int(el[e]) - 1 - tt
                    exp_rows.append((t, e, k, tt, int(el[e]), int(eo[e]) + tt, int(sp[e]), bool(ho[e, k]), nf, nf >= 10, nf >= 50, nf >= 100))
        n_t = int(((el - 1).sum()) * K)
        got = int((df['task'] == t).sum())
        if got != n_t:
            viol.append(f'{t}: rows {got} != {n_t}')
    exp = pd.DataFrame(exp_rows, columns=df.columns)
    dup = int(df.duplicated(['task', 'ep', 'cam', 't']).sum())
    a = df.sort_values(['task', 'ep', 'cam', 't']).reset_index(drop=True)
    b = exp.sort_values(['task', 'ep', 'cam', 't']).reset_index(drop=True)
    mism = {c: int((a[c].to_numpy() != b[c].to_numpy()).sum()) for c in df.columns} if len(a) == len(b) else 'length differs'
    ok = not viol and dup == 0 and isinstance(mism, dict) and all(v == 0 for v in mism.values())
    return {'pass': bool(ok), 'rows': int(len(df)), 'row_count_violations': viol, 'duplicates': dup, 'column_mismatches_vs_bruteforce': mism}


def f9(ds, M, rng, synthetic):
    from scipy.spatial.transform import Rotation as R
    Ld, Nz, S = M['loader'], M['noise'], M['synthetic']
    V = Ld.VantageDataset
    out = dict(**{'pass': True})
    th = dict(std=0.175, tol=0.15, jmax=0.35, omax=0.5, pos=1e-3, rot=1e-3)
    # (c) stored draw statistics
    jit, cjit, joff, coff = [], [], [], []
    for t in ds.tasks:
        f = ds.h5[t]
        jit.append(f['noise_joint_jitter'][:].ravel()); cjit.append(f['noise_cam_jitter'][:].ravel())
        joff.append(f['noise_joint_offset'][:].ravel()); coff.append(f['noise_cam_offset'][:].ravel())
    jit, cjit, joff, coff = map(np.concatenate, (jit, cjit, joff, coff))
    stats = dict(joint_jitter_std=float(jit.std()), cam_jitter_std=float(cjit.std()), jitter_absmax=float(max(abs(jit).max(), abs(cjit).max())),
                 offset_absmax=float(max(abs(joff).max(), abs(coff).max())), n_jitter=int(len(jit) + len(cjit)), n_offsets=int(len(joff) + len(coff)))
    # std of a normal truncated at 2 sigma is 0.88 sigma: the registered +-15% band is relative to 0.175 as written
    stats['std_rel_err'] = [abs(stats['joint_jitter_std'] / th['std'] - 1), abs(stats['cam_jitter_std'] / th['std'] - 1)]
    stats_ok = max(stats['std_rel_err']) <= th['tol'] and stats['jitter_absmax'] <= th['jmax'] + 1e-6 and stats['offset_absmax'] <= th['omax']
    out['draw_statistics'] = dict(stats, ok=bool(stats_ok))
    # (a)(b) loader behaviour
    v0 = V(ds.dir, split='all', W=10, context=4, views=2, require_full=False, noise=False, source='decomp', decomp_dir=os.path.join(ds.dir, 'decomp'), load_pixels=False)
    v1 = V(ds.dir, split='all', W=10, context=4, views=2, require_full=False, noise=True, source='decomp', decomp_dir=os.path.join(ds.dir, 'decomp'), load_pixels=False)
    exact_clean, det, camerr, jerr = True, True, 0.0, 0.0
    for _ in range(200):
        key = v0.draw_key(rng)
        ti, e, cams, t = key
        task = v0.task_names[ti]
        f = ds.h5[task]
        off, n = int(f['ep_offset'][e]), ds.n(task)
        a, b, b2 = v0.get(key), v1.get(key), v1.get(key)
        ct, _ = expected_ctx(t, 4, 1)
        rows = [off + i for i in ct]
        exact_clean &= np.array_equal(a['tool_pose_world'].numpy()[:, :n], np.stack([f['tool_pose_world'][r] for r in rows]))
        exact_clean &= np.array_equal(a['tool_pose_world_clean'].numpy()[:, :n], np.stack([f['tool_pose_world'][r] for r in rows]))
        for m, c in enumerate(cams):
            exact_clean &= np.array_equal(a['tool_pose_cam'][m].numpy()[:, :n], np.stack([f[f'tool_pose_cam{c}'][r] for r in rows]))
            exact_clean &= np.array_equal(a['cam_world_from_cam'][m].numpy(), f['cam_world_from_cam'][e, c])
            exact_clean &= np.array_equal(a['intrinsics'][m].numpy(), f['cam_intrinsics'][e, c])
            # camera orientation noise vs independent scipy composition at the current frame
            rv = f['noise_cam_offset'][e, c].astype(np.float64) + f['noise_cam_jitter'][rows[-1], c].astype(np.float64)
            Rn = f['cam_world_from_cam'][e, c][:3, :3] @ R.from_rotvec(np.radians(rv)).as_matrix()
            camerr = max(camerr, np.abs(b['cam_world_from_cam'][m].numpy()[:3, :3] - Rn).max())
            exact_clean &= np.array_equal(b['cam_world_from_cam'][m].numpy()[:3, 3], f['cam_world_from_cam'][e, c][:3, 3])
        det &= all(torch_eq(b[k], b2[k]) for k in b)
        # noise leaves action labels clean
        det &= torch_eq(a['action_cam'], b['action_cam'])
    out['noise_false_equals_stored'] = bool(exact_clean)
    out['noise_true_deterministic'] = bool(det)
    out['camera_noise_vs_scipy_max_abs_rot_matrix_err'] = float(camerr)
    cam_ok = camerr < 1e-9
    # (d) first-order vs exact on analytic kinematics
    lin_ok, lin = True, None
    if synthetic:
        pos_e, rot_e, rel_delta = [], [], []
        # (d1) loader path with the stored draws
        for _ in range(300):
            ti = int(rng.integers(len(v1.task_names)))
            task = v1.task_names[ti]
            f = ds.h5[task]
            e = int(rng.integers(f['ep_len'].shape[0])); t = int(rng.integers(0, int(f['ep_len'][e]) - 1))
            it = v1.get((ti, e, (0, 1), t))
            n = ds.n(task); off = int(f['ep_offset'][e])
            ct, _ = expected_ctx(t, 4, 1)
            for ci, c in enumerate(ct):
                q = f['tool_joints'][off + c].astype(np.float64)
                dq = np.radians(f['noise_joint_offset'][e].astype(np.float64) + f['noise_joint_jitter'][off + c].astype(np.float64))
                for i in range(n):
                    exact, _ = S.fk(q[i] + dq[i], i)
                    lin_pose = it['tool_pose_world'].numpy()[ci, i]
                    clean = it['tool_pose_world_clean'].numpy()[ci, i]
                    pe = np.linalg.norm(lin_pose[:3] - exact[:3]) / S.REACH_MM
                    re = np.radians(ang_deg(lin_pose[3:], exact[3:]))
                    pos_e.append(pe); rot_e.append(re)
                    rel_delta.append(np.linalg.norm(lin_pose[:3] - exact[:3]) / max(np.linalg.norm(exact[:3] - clean[:3]), 1e-12))
        # (d2) stress: every joint +-0.85 deg
        sp, sr, sd = [], [], []
        for _ in range(2000):
            q = rng.uniform(-0.8, 0.8, 6); dq = np.radians(0.85) * rng.choice([-1, 1], 6)
            tool = int(rng.integers(2))
            p0, J = S.fk(q, tool); ex, _ = S.fk(q + dq, tool)
            lin_p = Nz.perturb_pose_first_order(p0[None, None], J[None, None], dq[None, None])[0, 0]
            sp.append(np.linalg.norm(lin_p[:3] - ex[:3]) / S.REACH_MM); sr.append(np.radians(ang_deg(lin_p[3:], ex[3:])))
            sd.append(np.linalg.norm(lin_p[:3] - ex[:3]) / np.linalg.norm(ex[:3] - p0[:3]))
        lin = dict(loader_path=dict(pos_err_over_reach_max=float(max(pos_e)), rot_err_rad_max=float(max(rot_e)), n=len(pos_e),
                                    info_pos_err_over_first_order_delta_max=float(max(rel_delta))),
                   worst_case_0p85deg=dict(pos_err_over_reach_max=float(max(sp)), rot_err_rad_max=float(max(sr)), n=len(sp),
                                           info_pos_err_over_first_order_delta_max=float(max(sd))))
        lin_ok = max(max(pos_e), max(sp)) <= th['pos'] and max(max(rot_e), max(sr)) <= th['rot']
    out['first_order_vs_exact_kinematics'] = lin if synthetic else 'skipped (needs the synthetic analytic chain)'
    out['pass'] = bool(stats_ok and exact_clean and det and cam_ok and lin_ok)
    return out


def f10(ds, M, rng):
    from scipy.stats import chisquare
    Ld = M['loader']
    V, KS = Ld.VantageDataset, Ld.KeySampler
    res = {}
    for split in ('all', 'train'):
        v = V(ds.dir, split=split, W=10, context=4, views=1, load_pixels=False)
        keys = list(KS(v, 20000, seed=3))
        tf = np.bincount([k[0] for k in keys], minlength=len(v.tasks)) / len(keys)
        present = v.draw_tasks
        task_err = float(max(abs(tf[i] - 1 / len(present)) for i in present))
        cam_err, cam_info = 0.0, {}
        for ti in present:
            td = v.tasks[ti]
            kk = [k for k in keys if k[0] == ti]
            cf = np.bincount([k[2][0] for k in kk], minlength=td.K) / len(kk)
            # expected: mean over eligible episodes of uniform over that episode's eligible cameras
            el = v.elig[ti]
            exp = np.zeros(td.K)
            for e in el['eps']:
                exp[el['cams'][e]] += 1 / len(el['cams'][e])
            exp /= len(el['eps'])
            cam_err = max(cam_err, float(np.abs(cf - 1 / td.K).max())) if split == 'all' else cam_err
            cam_info[v.task_names[ti]] = dict(freq=cf.round(4).tolist(), uniform=round(1 / td.K, 4),
                                              max_abs_dev_from_exact_expectation=float(np.abs(cf - exp).max()))
        # start-t uniformity in the longest episode among draws
        cnt = {}
        for k in keys:
            cnt.setdefault((k[0], k[1]), []).append(k[3])
        (ti, e), ts = max(cnt.items(), key=lambda kv: len(v.tasks[kv[0][0]].ep_len) and v.tasks[kv[0][0]].ep_len[kv[0][1]] * 1000 + len(kv[1]))
        nst = int(v.elig[ti]['nstart'][e])
        nb = 10
        bins = (np.arange(nst) * nb // nst)
        exp_p = np.bincount(bins, minlength=nb) / nst
        obs = np.bincount(np.asarray(ts) * nb // nst, minlength=nb)
        p = float(chisquare(obs, exp_p * len(ts)).pvalue)
        res[split] = dict(task_freq=tf.round(4).tolist(), task_max_abs_dev=task_err, camera=cam_info,
                          camera_max_abs_dev_from_uniform=cam_err if split == 'all' else None,
                          long_episode=dict(task=v.task_names[ti], ep=e, ep_len=int(v.tasks[ti].ep_len[e]), draws=len(ts), chi2_p=p))
    ok = res['all']['task_max_abs_dev'] <= 0.03 and res['all']['camera_max_abs_dev_from_uniform'] <= 0.03 and \
        res['all']['long_episode']['chi2_p'] > 0.01 and res['train']['task_max_abs_dev'] <= 0.03 and res['train']['long_episode']['chi2_p'] > 0.01
    return {'pass': bool(ok), 'draws': 20000, 'splits': res,
            'note': "camera uniformity gated on split 'all' (all cameras eligible); on 'train' the exact eligibility-based expectation is reported instead"}


def f11(ds, M, rng):
    import torch
    Ld = M['loader']
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    v = Ld.VantageDataset(ds.dir, split='all', W=10, context=4, views=2, source='decomp', decomp_dir=os.path.join(ds.dir, 'decomp'))
    batch = torch.utils.data.default_collate([v[i] for i in range(2)])
    aug = Ld.PhotometricAug(param_dims=2)
    b = {k: x.to(dev) for k, x in batch.items()}
    g = torch.Generator(device=dev); g.manual_seed(0)
    nb = aug.apply_to_batch(b, g)
    g.manual_seed(0)
    nb2 = aug.apply_to_batch(b, g)
    labels_same = all(torch.equal(nb[k], b[k]) for k in b if k not in ('context', 'future'))
    dt_shape = nb['context'].dtype == torch.uint8 and nb['context'].shape == b['context'].shape and nb['future'].shape == b['future'].shape \
        and nb['future'].dtype == torch.uint8
    changed = not torch.equal(nb['context'], b['context'])
    determ = torch.equal(nb['context'], nb2['context'])
    x = b['context'][:, 0].float()
    y = aug(b['context'][:, 0], g).float()
    flip_h = (y - x.flip(-1)).abs().mean() > (y - x).abs().mean()
    flip_v = (y - x.flip(-2)).abs().mean() > (y - x).abs().mean()
    xf = aug(b['context'][:, 0].float() / 255, g)
    float_ok = xf.dtype == torch.float32 and xf.shape == b['context'][:, 0].shape
    # crop with intrinsics
    err = 0.0
    img = torch.zeros(3, 256, 256, dtype=torch.uint8)
    for _ in range(500):
        f = rng.uniform(150, 450)
        K = np.array([[f, 0, 128.0], [0, f, 128.0], [0, 0, 1]])
        X = np.array([rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(200, 500)])
        u = (K @ X)[:2] / X[2]
        h, w = int(rng.integers(64, 200)), int(rng.integers(64, 200))
        top, left = int(rng.integers(0, 256 - h + 1)), int(rng.integers(0, 256 - w + 1))
        oh, ow = (int(rng.integers(32, 300)), int(rng.integers(32, 300))) if rng.random() < 0.5 else (None, None)
        cim, K2 = Ld.crop_with_intrinsics(img, K, top, left, h, w, (oh, ow) if oh else None)
        sy, sx = (oh / h, ow / w) if oh else (1.0, 1.0)
        u2 = (K2 @ X)[:2] / X[2]
        exp = np.array([(u[0] - left) * sx, (u[1] - top) * sy])
        err = max(err, float(np.abs(u2 - exp).max()))
        assert cim.shape[-2:] == ((oh, ow) if oh else (h, w))
    # content: crop equals slice
    sl, _ = Ld.crop_with_intrinsics(batch['context'][0, 0, 0], np.eye(3), 10, 20, 50, 60)
    content_ok = torch.equal(sl, batch['context'][0, 0, 0][..., 10:60, 20:80])
    ok = labels_same and dt_shape and changed and determ and flip_h.item() and flip_v.item() and float_ok and err <= 1e-6 and content_ok
    return {'pass': bool(ok), 'device': dev, 'labels_untouched': bool(labels_same), 'dtype_shape_kept': bool(dt_shape), 'pixels_changed': bool(changed),
            'deterministic_with_generator': bool(determ), 'no_flip_signature': [bool(flip_h), bool(flip_v)], 'float_path_ok': bool(float_ok),
            'crop_projection_max_err_px': err, 'crop_content_equals_slice': bool(content_ok)}


def f12(ds, M, rng):
    Ld = M['loader']
    viol, per = [], {}
    for split in Ld.SPLITS:
        try:
            v = Ld.VantageDataset(ds.dir, split=split, W=10, views=1, load_pixels=False)
        except ValueError as exc:
            if 'no eligible samples' not in str(exc):
                raise
            per[split] = dict(empty=True, draws=0, draw_violations=0, structural_violations=0, eligible_samples=0)      # a small dataset may hold no episode of this split
            continue
        keys = list(Ld.KeySampler(v, 3000, seed=5))
        bad = 0
        for ti, e, cams, t in keys:
            task = v.task_names[ti]
            f = ds.h5[task]
            sp, held = int(f['ep_split'][e]), bool(f['cam_heldout'][e, cams[0]])
            ok = {'train': sp == 0 and not held, 'val': sp == 1 and not held, 'test_ep': sp == 2 and not held,
                  'test_cam': sp <= 1 and held, 'test_ep_cam': sp == 2 and held, 'all': True}[split]
            bad += not ok
        # structural: all eligible episodes/cameras
        struct_bad = 0
        for ti, td in enumerate(v.tasks):
            f = ds.h5[v.task_names[ti]]
            sp_all, ho_all = f['ep_split'][:], f['cam_heldout'][:]
            for e in v.elig[ti]['eps']:
                for c in v.elig[ti]['cams'][e]:
                    if split == 'train':
                        struct_bad += ho_all[e, c] or sp_all[e] != 0
                    if split in ('test_cam', 'test_ep_cam'):
                        struct_bad += not ho_all[e, c]
                    if split == 'train' and sp_all[e] == 2:
                        struct_bad += 1
        per[split] = dict(draws=len(keys), draw_violations=int(bad), structural_violations=int(struct_bad), eligible_samples=v.n_eligible)
        if bad or struct_bad:
            viol.append(split)
    # test episodes never in train
    leak = 0
    for t in ds.tasks:
        f = ds.h5[t]
        v = Ld.VantageDataset(ds.dir, tasks=[t], split='train', W=10, views=1, load_pixels=False)
        leak += int(np.isin(v.elig[0]['eps'], np.flatnonzero(f['ep_split'][:] == 2)).sum())
    return {'pass': not viol and leak == 0, 'splits': per, 'empty_splits': sorted(k for k, r in per.items() if r.get('empty')), 'test_episodes_in_train': leak}


# ------------------------------------------------------------------------------------------------ main


def main():
    if '--bench-worker' in sys.argv:
        bench_worker(json.loads(sys.argv[sys.argv.index('--bench-worker') + 1]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-dir', help='default: $VANTAGE_DATA_ROOT/ds')
    ap.add_argument('--episodes-dir')
    ap.add_argument('--out')
    ap.add_argument('--synthetic', action='store_true', help='dataset is synthetic: enables the analytic-kinematics part of F9')
    ap.add_argument('--skip-bench', action='store_true')
    ap.add_argument('--only', help='comma list of checks, e.g. F3,F8')
    ap.add_argument('--bench-timeout', type=int, default=900)
    ap.add_argument('--bench-batches-scale', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    from vantage.dataset import config as _C
    args.dataset_dir = args.dataset_dir or _C.data_path('ds')
    out_path = args.out or 'dataset-format-report.json'
    M = load_modules()
    ds = DS(args.dataset_dir)
    rng = np.random.default_rng(args.seed)
    want = set(args.only.split(',')) if args.only else None
    def run(name, fn, *a):
        if want is not None and name not in want:
            return {'pass': None, 'status': 'not run'}
        print(f'[{name}] ...', flush=True)
        try:
            return fn(*a)
        except Exception as exc:                  # one crashing check must not lose the report of the others
            import traceback
            traceback.print_exc()
            return {'pass': False, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'[:400]}
    results = {}
    t0 = time.time()
    results['F1'] = run('F1', f1, ds, args.episodes_dir, M)
    results['F2'] = run('F2', f2, ds, M)
    results['F3'] = run('F3', f3, ds, M, args.dataset_dir)
    if results['F3'].get('pass') is not None:
        results['F3']['pixel_level'] = f3_pixels(ds, M, rng)
        results['F3']['pass'] = bool(results['F3']['pass'] and results['F3']['pixel_level']['pass'])
    results['F4'] = run('F4', f4, ds, M, rng)
    results['F5'] = {'pass': None, 'status': 'skipped'} if args.skip_bench else run('F5', f5, ds, args)
    results['F6'] = run('F6', f6, ds, M)
    results['F7'] = run('F7', f7, ds, rng)
    results['F8'] = run('F8', f8, ds)
    results['F9'] = run('F9', f9, ds, M, rng, args.synthetic)
    results['F10'] = run('F10', f10, ds, M, rng)
    results['F11'] = run('F11', f11, ds, M, rng)
    results['F12'] = run('F12', f12, ds, M, rng)
    doc = dict(dataset_dir=args.dataset_dir, synthetic=args.synthetic, run_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               host=platform.node(), seed=args.seed, wall_s=time.time() - t0,
               summary={k: v.get('pass') for k, v in results.items()}, checks=results)
    tmp = out_path + '.tmp'
    json.dump(doc, open(tmp, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, out_path)
    print(json.dumps(doc['summary']), '->', out_path)


if __name__ == '__main__':
    main()

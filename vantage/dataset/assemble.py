"""Assemble per-episode npz files into {task}.h5 (+ eval sidecar, index.parquet, splits.json, decompressed copy).

Input contract: see vantage/docs/dataset.md and `python -m vantage assemble --help`.
Camera-frame labels are computed here (labels.py); nothing is overwritten (atomic tmp + rename, refuses existing files).
numpy/h5py/pandas only (no torch/warp/newton); `decompress` writes the channels-first `.npy` copy the loader reads.
"""
from __future__ import annotations

import glob
import json
import os

import h5py
import numpy as np

from . import labels as L
from . import index as index_mod

REQUIRED = ['pixels', 'tool_pose_world', 'gripper_state', 'gripper_target', 'success', 'action_exec', 'tool_joints',
            'tool_jac', 'cam_intrinsics', 'cam_world_from_cam', 'cam_descriptor', 'cam_heldout', 'noise_joint_offset',
            'noise_joint_jitter', 'noise_cam_offset', 'noise_cam_jitter', 'meta_json']
EVAL_KEYS = ['depth', 'obj_pos_world', 'obj_names']
STD_FLOOR = 1e-3
SPLIT_NAMES = {0: 'train', 1: 'val', 2: 'test'}
STR = h5py.string_dtype('utf-8')
SCHEMA = 'vantage-dataset-v1'


def _atomic_target(path, overwrite=False):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f'refusing to overwrite {path}')
    return path + '.tmp'


def scan_episode(path):
    z = np.load(path, allow_pickle=False)
    missing = [k for k in REQUIRED if k not in z.files]
    if missing:
        raise KeyError(f'{path}: missing keys {missing}')
    meta = json.loads(str(z['meta_json']))
    T, n = z['tool_pose_world'].shape[:2]
    K = z['cam_intrinsics'].shape[0]
    shp = dict(pixels=(K, T, 256, 256, 3), tool_pose_world=(T, n, 7), gripper_state=(T, n), gripper_target=(T, n),
               success=(T,), tool_joints=(T, n, 6), tool_jac=(T, n, 6, 6), cam_intrinsics=(K, 3, 3),
               cam_world_from_cam=(K, 4, 4), cam_descriptor=(K, 6), cam_heldout=(K,), noise_joint_offset=(n, 6),
               noise_joint_jitter=(T, n, 6), noise_cam_offset=(K, 3), noise_cam_jitter=(T, K, 3))
    for k, s in shp.items():
        got = z[k].shape
        if got != s:
            raise ValueError(f'{path}: {k} shape {got} != {s}')
    if (T - 1) % 2 or T < 3:
        raise ValueError(f'{path}: T={T} must be 2A+1')
    adim = z['action_exec'].shape[1]
    if z['action_exec'].shape[0] != T:
        raise ValueError(f'{path}: action_exec length')
    flag = str(meta['causality_flag'])
    if not flag:
        raise ValueError(f'{path}: empty causality_flag')
    has_eval = all(k in z.files for k in EVAL_KEYS)
    return dict(path=path, T=T, n=n, K=K, adim=adim, meta=meta, has_eval=has_eval)


def _vlen(f, name, values):
    f.create_dataset(name, data=np.array(values, dtype=object), dtype=STR)


def assemble_task(task, ep_paths, out_dir, overwrite=False, log=print):
    """Write out_dir/{task}.h5 (+ _eval.h5).  Returns dict with paths and summary."""
    ep_paths = sorted(ep_paths)
    infos = [scan_episode(p) for p in ep_paths]
    n, K, adim = infos[0]['n'], infos[0]['K'], infos[0]['adim']
    for i in infos:
        if (i['n'], i['K'], i['adim']) != (n, K, adim):
            raise ValueError(f"{i['path']}: (n,K,adim) differs from the first episode")
        if i['meta']['task'] != task:
            raise ValueError(f"{i['path']}: meta task {i['meta']['task']} != {task}")
    E = len(infos)
    lens = np.array([i['T'] for i in infos], np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    N = int(lens.sum())
    out_h5 = os.path.join(out_dir, f'{task}.h5')
    tmp = _atomic_target(out_h5, overwrite)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(tmp):
        os.remove(tmp)
    metas = [i['meta'] for i in infos]
    split = np.array([m['split'] for m in metas], np.int8)
    stats_world, stats_cam = [], []
    with h5py.File(tmp, 'w') as f:
        f.attrs.update(task=task, n_tools=n, n_cams=K, n_joints=6, fps=10.0, schema=SCHEMA,
                       ep_files=json.dumps([os.path.basename(p) for p in ep_paths]))
        f.create_dataset('ep_offset', data=offs)
        f.create_dataset('ep_len', data=lens.astype(np.int32))
        for k in range(K):
            f.create_dataset(f'pixels_cam{k}', (N, 256, 256, 3), np.uint8, chunks=(1, 256, 256, 3),
                             compression='gzip', compression_opts=1)
        mk = lambda name, shape, dt: f.create_dataset(name, shape, dt)
        mk('timestamp', (N,), np.float32); mk('progress', (N,), np.float32); mk('success', (N,), bool)
        mk('tool_pose_world', (N, n, 7), np.float64)
        for k in range(K):
            mk(f'tool_pose_cam{k}', (N, n, 7), np.float64)
            mk(f'action_cam{k}', (N, n * 7), np.float64)
        mk('gripper_state', (N, n), np.float32); mk('gripper_target', (N, n), np.float32)
        mk('action_world', (N, n * 7), np.float64); mk('action_valid', (N,), bool)
        mk('action_exec', (N, adim), np.float32)
        mk('tool_joints', (N, n, 6), np.float32); mk('tool_jac', (N, n, 6, 6), np.float32)
        mk('noise_joint_offset', (E, n, 6), np.float32); mk('noise_joint_jitter', (N, n, 6), np.float32)
        mk('noise_cam_offset', (E, K, 3), np.float32); mk('noise_cam_jitter', (N, K, 3), np.float32)
        mk('cam_intrinsics', (E, K, 3, 3), np.float64); mk('cam_world_from_cam', (E, K, 4, 4), np.float64)
        mk('cam_descriptor', (E, K, 6), np.float32); mk('cam_heldout', (E, K), bool)
        heldout_all = np.zeros((E, K), bool)
        for e, info in enumerate(infos):
            z = np.load(info['path'], allow_pickle=False)
            T, o = info['T'], int(offs[e])
            sl = slice(o, o + T)
            pose = z['tool_pose_world'].astype(np.float64)
            pix = z['pixels']
            for k in range(K):
                f[f'pixels_cam{k}'][sl] = pix[k]
            del pix
            f['timestamp'][sl] = (np.arange(T) * 0.1).astype(np.float32)
            f['progress'][sl] = (np.arange(T) / (T - 1)).astype(np.float32)
            f['success'][sl] = z['success']
            f['tool_pose_world'][sl] = pose
            Tw = z['cam_world_from_cam'].astype(np.float64)
            held = z['cam_heldout'].astype(bool)
            heldout_all[e] = held
            for k in range(K):
                f[f'tool_pose_cam{k}'][sl] = L.pose_world_to_cam(pose, Tw[k])
            gt = z['gripper_target']
            aw = L.actions_from_poses(pose, gt, dtype=np.float64)
            f['action_world'][sl] = aw
            for k in range(K):
                ac = L.actions_from_poses(pose, gt, Tw[k], dtype=np.float64)
                f[f'action_cam{k}'][sl] = ac
                if split[e] == 0 and not held[k]:
                    stats_cam.append(ac[:-1])
            if split[e] == 0:
                stats_world.append(aw[:-1])
            f['gripper_state'][sl] = z['gripper_state']; f['gripper_target'][sl] = gt
            av = np.ones(T, bool); av[-1] = False
            f['action_valid'][sl] = av
            f['action_exec'][sl] = z['action_exec']
            for name in ('tool_joints', 'tool_jac', 'noise_joint_jitter', 'noise_cam_jitter'):
                f[name][sl] = z[name]
            for name in ('noise_joint_offset', 'noise_cam_offset', 'cam_intrinsics', 'cam_descriptor'):
                f[name][e] = z[name]
            f['cam_world_from_cam'][e] = Tw
            f['cam_heldout'][e] = held
            log(f'[assemble] {task} ep {e + 1}/{E} T={T}')
        f['action'] = f['action_cam0']  # hard link alias (the name LeWAM-style readers expect)
        f.create_dataset('ep_task_id', data=np.array([m['task_id'] for m in metas], np.int32))
        f.create_dataset('ep_seed', data=np.array([m['seed'] for m in metas], np.int64))
        f.create_dataset('ep_scale', data=np.array([m['scale'] for m in metas], np.float32))
        f.create_dataset('ep_split', data=split)
        f.create_dataset('ep_target_ring', data=np.array([int(m.get('target_ring', -1)) for m in metas], np.int16))     # NeedleRings target ring id, -1 for the other tasks
        f.create_dataset('ep_success_strict', data=np.array([m['success_strict'] for m in metas], bool))
        f.create_dataset('ep_success_first_t', data=np.array([m['success_first_t'] for m in metas], np.int32))
        for name, width, key in (('ep_causality_flag', 192, 'causality_flag'), ('ep_oracle', 96, 'oracle')):
            vals = [str(m[key]).encode() for m in metas]
            if any(len(v) > width or not v for v in vals):
                raise ValueError(f'{key}: empty or longer than {width} bytes')
            f.create_dataset(name, data=np.array(vals, dtype=f'S{width}'))
        _vlen(f, 'ep_rand_json', [json.dumps(m['rand']) for m in metas])
        _vlen(f, 'ep_meta_json', [json.dumps(m['meta']) for m in metas])
        _vlen(f, 'ep_file', [os.path.basename(p) for p in ep_paths])
        g = f.create_group('action_stats')
        for nm, lst in (('world', stats_world), ('cam', stats_cam)):
            if not lst:  # no train episodes: fall back to all
                lst = [np.zeros((1, n * 7), np.float32)]
            a = np.concatenate(lst).astype(np.float64)
            g.create_dataset(f'mean_{nm}', data=a.mean(0).astype(np.float32))
            g.create_dataset(f'std_{nm}', data=np.maximum(a.std(0), STD_FLOOR).astype(np.float32))
            g.attrs[f'n_{nm}'] = len(a)
    os.replace(tmp, out_h5)
    res = dict(h5=out_h5, n_frames=N, n_eps=E, K=K, n=n, eval=None)
    # eval sidecar
    ev = [e for e, i in enumerate(infos) if i['has_eval'] and split[e] == 2]
    if ev:
        out_ev = os.path.join(out_dir, f'{task}_eval.h5')
        tmp = _atomic_target(out_ev, overwrite)
        if os.path.exists(tmp):
            os.remove(tmp)
        elens = lens[ev]
        eoffs = np.concatenate([[0], np.cumsum(elens)[:-1]])
        Ne = int(elens.sum())
        zs = [np.load(infos[e]['path'], allow_pickle=False) for e in ev]
        m = zs[0]['obj_pos_world'].shape[1]
        names = zs[0]['obj_names']
        with h5py.File(tmp, 'w') as f:
            f.create_dataset('ep_index', data=np.array(ev, np.int64))
            f.create_dataset('ep_offset', data=eoffs); f.create_dataset('ep_len', data=elens.astype(np.int32))
            for k in range(K):
                f.create_dataset(f'depth_cam{k}', (Ne, 256, 256), np.float16, chunks=(1, 256, 256),
                                 compression='gzip', compression_opts=1)
            f.create_dataset('obj_pos_world', (Ne, m, 3), np.float64)
            f.create_dataset('obj_names', data=np.array([str(s) for s in names], dtype=object), dtype=STR)
            for z, o, T in zip(zs, eoffs, elens):
                if z['obj_pos_world'].shape[1] != m or list(z['obj_names']) != list(names):
                    raise ValueError('eval: inconsistent object lists')
                d = z['depth'].astype(np.float16)
                d = np.where(np.isfinite(d), d, np.float16(0))
                for k in range(K):
                    f[f'depth_cam{k}'][o:o + T] = d[k]
                f['obj_pos_world'][o:o + T] = z['obj_pos_world']
        os.replace(tmp, out_ev)
        res['eval'] = out_ev
    res['heldout_descriptors'] = _heldout_descriptors(out_h5)
    return res


def _heldout_descriptors(h5_path):
    with h5py.File(h5_path, 'r') as f:
        d, h = f['cam_descriptor'][:], f['cam_heldout'][:]
    rows = np.unique(np.round(d[h].astype(np.float64), 3), axis=0) if h.any() else np.zeros((0, 6))
    return rows.tolist()


def write_splits_json(h5_paths, out_path, overwrite=False):
    tmp = _atomic_target(out_path, overwrite)
    doc = dict(split_names=SPLIT_NAMES, tasks={}, note='heldout descriptors: [az, el, dist_mm, vfov, az_rel, flag] unique rows of cam_descriptor where cam_heldout')
    for p in h5_paths:
        with h5py.File(p, 'r') as f:
            task = f.attrs['task']
            doc['tasks'][task] = dict(
                n_tools=int(f.attrs['n_tools']), n_cams=int(f.attrs['n_cams']),
                episodes=[dict(ep=e, file=f['ep_file'][e].decode() if isinstance(f['ep_file'][e], bytes) else f['ep_file'][e],
                               seed=int(f['ep_seed'][e]), split=int(f['ep_split'][e]), ep_len=int(f['ep_len'][e]),
                               heldout_cams=[int(k) for k in np.flatnonzero(f['cam_heldout'][e])])
                          for e in range(f['ep_len'].shape[0])],
                heldout_descriptors=_heldout_descriptors(p))
    with open(tmp, 'w') as fh:
        json.dump(doc, fh, indent=1)
    os.replace(tmp, out_path)


ROWS_PER_READ = 1024


def decompress(h5_path, decomp_dir, K):
    """Write `<decomp_dir>/<stem>/pixels_cam{k}.npy` (uint8, channels-first (N,3,H,W)) for every camera column plus `meta.json`.

    The copy trades disk space (N x 3 x H x W bytes per camera) for loading speed: the loader memory-maps it instead of decompressing gzip frames.
    """
    stem = os.path.splitext(os.path.basename(h5_path))[0]
    out_dir = os.path.join(decomp_dir, stem)
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, 'meta.json')
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {'views': {}}
    with h5py.File(h5_path, 'r') as f:
        for k in range(K):
            col = f'pixels_cam{k}'
            src = f[col]
            N, H, W, C = src.shape
            final = os.path.join(out_dir, col + '.npy')
            partial = final + '.partial'
            out = np.lib.format.open_memmap(partial, mode='w+', dtype=np.uint8, shape=(N, C, H, W))
            for i in range(0, N, ROWS_PER_READ):
                rows = src[i:i + ROWS_PER_READ]
                out[i:i + len(rows)] = rows.transpose(0, 3, 1, 2)
            out.flush()
            del out
            os.replace(partial, final)
            meta['views'][col] = [N, C, H, W]
    meta['source'] = os.path.abspath(h5_path)
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=1)
    return out_dir


def assemble_dataset(task_dirs, out_dir, do_decompress=True, decomp_dir=None, overwrite=False, log=print):
    """task_dirs: {task: dir with ep*.npz}."""
    os.makedirs(out_dir, exist_ok=True)
    targets = [os.path.join(out_dir, x) for x in ('index.parquet', 'splits.json')]
    targets += [os.path.join(out_dir, f'{t}.h5') for t in task_dirs] + [os.path.join(out_dir, f'{t}_eval.h5') for t in task_dirs]
    exist = [t for t in targets if os.path.exists(t)]
    if exist and not overwrite:
        raise FileExistsError(f'refusing to overwrite: {exist}')
    h5s, summary = [], {}
    for task, d in task_dirs.items():
        files = sorted(glob.glob(os.path.join(d, 'ep*.npz')))
        if not files:
            raise FileNotFoundError(f'no ep*.npz in {d}')
        r = assemble_task(task, files, out_dir, overwrite=overwrite, log=log)
        h5s.append(r['h5']); summary[task] = r
    index_mod_path = os.path.join(out_dir, 'index.parquet')
    _atomic_target(index_mod_path, overwrite)
    index_mod.build_index(h5s, index_mod_path)
    write_splits_json(h5s, os.path.join(out_dir, 'splits.json'), overwrite=overwrite)
    if do_decompress:
        decomp_dir = decomp_dir or os.path.join(out_dir, 'decomp')
        for task, r in summary.items():
            decompress(r['h5'], decomp_dir, r['K'])
    return summary


def rebuild_index(out_dir):
    """Re-derive index.parquet and splits.json from the *.h5 already in out_dir (explicit overwrite of derived files)."""
    h5s = sorted(p for p in glob.glob(os.path.join(out_dir, '*.h5')) if not p.endswith('_eval.h5'))
    index_mod.build_index(h5s, os.path.join(out_dir, 'index.parquet'))
    write_splits_json(h5s, os.path.join(out_dir, 'splits.json'), overwrite=True)
    return h5s

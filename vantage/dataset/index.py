"""index.parquet (spec 1.4): one row per (task, episode, camera, start t), t = 0 .. ep_len-2.  numpy/h5py/pandas only."""
from __future__ import annotations

import os

import h5py
import numpy as np
import pandas as pd

FULL_WINDOWS = (10, 50, 100)


def build_task_index(h5_path, task=None):
    with h5py.File(h5_path, 'r') as f:
        task = task or f.attrs['task']
        ep_offset, ep_len = f['ep_offset'][:].astype(np.int64), f['ep_len'][:].astype(np.int64)
        split, heldout = f['ep_split'][:], f['cam_heldout'][:]
    E, K = heldout.shape
    ep_idx, t = [], []
    for e in range(E):
        ep_idx.append(np.full(ep_len[e] - 1, e))
        t.append(np.arange(ep_len[e] - 1))
    ep_idx, t = np.concatenate(ep_idx), np.concatenate(t)
    base = pd.DataFrame(dict(ep=ep_idx.astype(np.int32), t=t.astype(np.int32)))
    frames = []
    for k in range(K):
        d = base.copy()
        d['cam'] = np.int16(k)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    e = df['ep'].to_numpy()
    df['task'] = task
    df['ep_len'] = ep_len[e].astype(np.int32)
    df['row'] = (ep_offset[e] + df['t'].to_numpy()).astype(np.int64)
    df['split'] = split[e].astype(np.int8)
    df['cam_heldout'] = heldout[e, df['cam'].to_numpy()]
    df['n_future'] = (df['ep_len'] - 1 - df['t']).astype(np.int32)
    for w in FULL_WINDOWS:
        df[f'full{w}'] = df['n_future'] >= w
    cols = ['task', 'ep', 'cam', 't', 'ep_len', 'row', 'split', 'cam_heldout', 'n_future'] + [f'full{w}' for w in FULL_WINDOWS]
    return df[cols].sort_values(['ep', 'cam', 't'], kind='stable').reset_index(drop=True)


def build_index(h5_paths, out_path):
    """Concatenate the per-task indices and write atomically."""
    df = pd.concat([build_task_index(p) for p in h5_paths], ignore_index=True)
    tmp = out_path + '.tmp'
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    return df

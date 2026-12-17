"""Torch loader for the viewpoint-variation dataset (see vantage/docs/dataset.md).

Sampling design (documented choice): a MAP-STYLE `VantageDataset` plus a custom `KeySampler`.
  * `KeySampler` draws the sampling unit  task -> episode -> camera(s) -> start t  with an explicit rng
    (uniform over tasks present, uniform over eligible episodes of the task, uniform over the split's
    eligible cameras of the episode (M without replacement), uniform over valid starts of the episode).
  * `DataLoader(ds, batch_size=B, sampler=KeySampler(ds, n, seed), num_workers=...)` : the sampler lives in the
    main process (no per-worker rng duplication), the dataset maps a key to an item.
  * `ds[int]` also works (the key is drawn from rng([seed, epoch, idx])), so a plain DataLoader(ds, shuffle=False)
    is a valid random-sampled stream.  Not uniform over frames.

Item (views=1 drops the leading M dimension of camera-dependent entries; C = context frames, W = chunk length):
  context (M,C,3,H,W) uint8, context_pad (C,) bool (True = padded copy of the episode's first frame),
  future (M,W,3,H,W) uint8 (frames t+1..t+W; past the terminal frame they repeat the last frame), future_valid (W,),
  intrinsics (M,3,3), cam_world_from_cam (M,4,4), cam_descriptor (M,6), cam_heldout (M,),
  tool_pose_cam (M,C,n,7), tool_pose_world (C,n,7), action_cam (M,W,n*7) normalised, action_cam_raw, action_world (W,n*7)
  raw, action_world_norm, action_valid (W,), timestamps (C+W,), progress, gripper_state (C,n), task_id, ep, t, cam (M,),
  context_t / future_t (offsets inside the episode, int64), tool_mask (n_max,), plus *_clean entries.
Tasks with different tool counts are zero-padded to n_max (tool_mask marks real tools).
Only numpy + h5py + torch are imported (no isaac/newton/warp, no lewam except inside to_trajectory_dataset).
"""
from __future__ import annotations

import json
import os
import sys
import types

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from . import labels as L
from . import noise as N

SPLITS = ('train', 'val', 'test_ep', 'test_cam', 'test_ep_cam', 'all')


def split_eligibility(ep_split, cam_heldout, split):
    """-> ep_ok (E,) bool, cam_ok (E,K) bool for a named split (spec 1.5).  ep_split 0/1/2 = train/val/test."""
    ep_split, held = np.asarray(ep_split), np.asarray(cam_heldout, bool)
    if split == 'train':
        e = ep_split == 0; c = ~held
    elif split == 'val':
        e = ep_split == 1; c = ~held
    elif split == 'test_ep':
        e = ep_split == 2; c = ~held
    elif split == 'test_cam':
        e = ep_split <= 1; c = held
    elif split == 'test_ep_cam':
        e = ep_split == 2; c = held
    elif split == 'all':
        e = np.ones_like(ep_split, bool); c = np.ones_like(held)
    else:
        raise ValueError(f'unknown split {split!r}; one of {SPLITS}')
    return e, c & e[:, None]


# ------------------------------------------------------------------ frame readers


class _Frames:
    """uint8 (3,H,W) frames of one task: source 'decomp' (np.load mmap_mode='c' of <decomp>/<stem>/pixels_cam{k}.npy)
    or 'h5' (per-process h5py handle, the H5Frames idea)."""

    def __init__(self, h5_path, K, source, decomp_dir):
        assert source in ('decomp', 'h5'), source
        self.h5_path, self.K, self.source = h5_path, K, source
        self.stem = os.path.splitext(os.path.basename(h5_path))[0]
        self.decomp_dir = decomp_dir
        self._pid, self._cols = None, None
        self._pid_fh, self._fh = None, {}
        if source == 'decomp':
            for k in range(K):
                p = self._npy(k)
                if not os.path.isfile(p):
                    raise FileNotFoundError(f'{p} missing: run `python -m vantage assemble` (it writes the decompressed copy)')

    def _npy(self, k):
        return os.path.join(self.decomp_dir, self.stem, f'pixels_cam{k}.npy')

    def __getstate__(self):
        return {**self.__dict__, '_pid': None, '_cols': None, '_pid_fh': None, '_fh': {}}

    def _open(self):
        if self._pid != os.getpid():  # handles/memmaps are re-opened inside each DataLoader worker
            if self.source == 'decomp':
                self._cols = [np.load(self._npy(k), mmap_mode='c') for k in range(self.K)]
                self._file = None
            else:
                self._file = h5py.File(self.h5_path, 'r', rdcc_nbytes=64 * 1024 ** 2, rdcc_nslots=1009)
                self._cols = [self._file[f'pixels_cam{k}'] for k in range(self.K)]
            self._pid = os.getpid()
        return self._cols

    def _open_fh(self, cam):
        if self._pid_fh != os.getpid():
            self._fh = {}; self._pid_fh = os.getpid()
        if cam not in self._fh:
            mm = np.load(self._npy(cam), mmap_mode='r')        # header only: offset and shape; no pixel page is touched
            self._fh[cam] = (open(self._npy(cam), 'rb', buffering=0), int(mm.offset), int(np.prod(mm.shape[1:])))
            del mm
        return self._fh[cam]

    def read_into(self, cam, rows, out):
        """Fill out (len(rows),3,H,W) uint8 (C-contiguous numpy view) with the requested frames. 'decomp' uses pread into the destination (no mmap, so the page cache is not counted in the
        worker's RSS and there is no intermediate copy); repeated rows are copied, runs of consecutive rows are one read."""
        rows = np.asarray(rows, np.int64)
        if self.source != 'decomp':
            out[:] = self.read(cam, rows)
            return
        fh, off, rb = self._open_fh(cam)
        i, n = 0, len(rows)
        while i < n:
            if i > 0 and rows[i] == rows[i - 1]:
                out[i] = out[i - 1]; i += 1; continue
            j = i + 1
            while j < n and rows[j] == rows[j - 1] + 1:
                j += 1
            fh.seek(off + int(rows[i]) * rb)
            buf = memoryview(out[i:j]).cast('B')
            got = fh.readinto(buf)
            if got != (j - i) * rb:
                raise IOError(f'short read {got} of {(j - i) * rb} bytes from {self._npy(cam)}')
            i = j

    def read(self, cam, rows):
        """rows: int array (any order, repeats allowed) -> (len(rows), 3, H, W) uint8."""
        col = self._open()[cam]
        rows = np.asarray(rows, np.int64)
        u, inv = np.unique(rows, return_inverse=True)
        contiguous = len(u) == u[-1] - u[0] + 1
        if self.source == 'decomp':
            fr = np.ascontiguousarray(col[u[0]:u[-1] + 1] if contiguous else col[u])
        else:
            fr = col[u[0]:u[-1] + 1] if contiguous else np.stack([col[int(i)] for i in u])
            fr = np.ascontiguousarray(fr.transpose(0, 3, 1, 2))
        return fr[inv]


class _TaskData:
    def __init__(self, dataset_dir, task, source, decomp_dir, noise, load_pixels):
        self.task = task
        self.path = os.path.join(dataset_dir, f'{task}.h5')
        with h5py.File(self.path, 'r') as f:
            self.n, self.K = int(f.attrs['n_tools']), int(f.attrs['n_cams'])
            rd = lambda k: f[k][:]
            self.ep_offset, self.ep_len = rd('ep_offset').astype(np.int64), rd('ep_len').astype(np.int64)
            self.ep_split, self.cam_heldout = rd('ep_split'), rd('cam_heldout').astype(bool)
            self.task_id = int(f['ep_task_id'][0])
            self.target_ring = rd('ep_target_ring').astype(np.int64) if 'ep_target_ring' in f else np.full(len(self.ep_len), -1, np.int64)      # NeedleRings target ring id, -1 otherwise
            self.intr, self.T_wc, self.desc = rd('cam_intrinsics'), rd('cam_world_from_cam'), rd('cam_descriptor')
            self.pose_w = rd('tool_pose_world')
            self.pose_cam = np.stack([rd(f'tool_pose_cam{k}') for k in range(self.K)])      # (K,N,n,7)
            self.act_cam = np.stack([rd(f'action_cam{k}') for k in range(self.K)])          # (K,N,n*7)
            self.act_w = rd('action_world')
            self.gstate, self.timestamp, self.progress = rd('gripper_state'), rd('timestamp'), rd('progress')
            st = f['action_stats']
            self.stats = {k: st[k][:].astype(np.float32) for k in ('mean_cam', 'std_cam', 'mean_world', 'std_world')}
            self.noise = noise
            if noise:
                self.joints, self.jac = rd('tool_joints'), rd('tool_jac')
                self.jn_off, self.jn_jit = rd('noise_joint_offset'), rd('noise_joint_jitter')
                self.cn_off, self.cn_jit = rd('noise_cam_offset'), rd('noise_cam_jitter')
        self.frames = _Frames(self.path, self.K, source, decomp_dir) if load_pixels else None


class KeySampler(Sampler):
    """Task-first sampler yielding keys (task_idx, ep, cams tuple, t).  See module docstring."""

    def __init__(self, ds, num_samples, seed=0, epoch=0):
        self.ds, self.num_samples, self.seed, self.epoch = ds, int(num_samples), seed, epoch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        rng = np.random.default_rng([self.seed, 7, self.epoch])
        for _ in range(self.num_samples):
            yield self.ds.draw_key(rng)


class VantageDataset(Dataset):
    def __init__(self, dataset_dir, tasks=None, split='train', W=10, context=4, context_stride=1, views=1,
                 require_full=True, noise=False, source='decomp', decomp_dir=None, normalize=True, seed=0,
                 epoch_len=None, load_pixels=True, pad_tools=True):
        assert split in SPLITS, split
        self.dir, self.split, self.W, self.C, self.stride, self.M = dataset_dir, split, int(W), int(context), int(context_stride), int(views)
        self.require_full, self.noise, self.normalize, self.seed, self.epoch = require_full, noise, normalize, seed, 0
        self.load_pixels, self.pad_tools = load_pixels, pad_tools
        decomp_dir = decomp_dir or os.path.join(dataset_dir, 'decomp')
        if tasks is None:
            tasks = sorted(os.path.basename(p)[:-3] for p in os.listdir(dataset_dir)
                           if p.endswith('.h5') and not p.endswith('_eval.h5'))
        self.tasks = [_TaskData(dataset_dir, t, source, decomp_dir, noise, load_pixels) for t in tasks]
        self.task_names = list(tasks)
        self.n_max = max(t.n for t in self.tasks) if pad_tools else None
        # eligibility: per task list of (ep, eligible cam array, number of valid starts)
        self.elig, self.draw_tasks = [], []
        total = 0
        for ti, td in enumerate(self.tasks):
            ep_ok, cam_ok = split_eligibility(td.ep_split, td.cam_heldout, split)
            nstart = td.ep_len - self.W if require_full else td.ep_len - 1   # valid t in [0, nstart)
            eps = [e for e in range(len(td.ep_len)) if ep_ok[e] and cam_ok[e].sum() >= self.M and nstart[e] >= 1]
            self.elig.append(dict(eps=np.array(eps, np.int64), cams=[np.flatnonzero(cam_ok[e]) for e in range(len(td.ep_len))],
                                  nstart=nstart))
            if eps:
                self.draw_tasks.append(ti)
                total += int(sum(nstart[e] * len(self.elig[-1]['cams'][e]) for e in eps))
        if not self.draw_tasks:
            raise ValueError(f'split {split!r} (W={W}, views={views}) has no eligible samples')
        self.n_eligible = total
        self.epoch_len = int(epoch_len or total)

    # ---- sampling
    def draw_key(self, rng):
        ti = self.draw_tasks[rng.integers(len(self.draw_tasks))]
        el = self.elig[ti]
        ep = int(el['eps'][rng.integers(len(el['eps']))])
        cams = el['cams'][ep]
        cam = tuple(int(c) for c in (rng.choice(cams, self.M, replace=False) if self.M < len(cams) else rng.permutation(cams)))
        t = int(rng.integers(el['nstart'][ep]))
        return (ti, ep, cam, t)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = self.draw_key(np.random.default_rng([self.seed, self.epoch, int(key)]))
        return self.get(key)

    # ---- item
    def _pad(self, a, axis, n):
        if not self.pad_tools or a.shape[axis] == self.n_max:
            return a
        shape = list(a.shape); shape[axis] = self.n_max - a.shape[axis]
        return np.concatenate([a, np.zeros(shape, a.dtype)], axis=axis)

    def _padflat(self, a, n):  # (..., n*7) -> (..., n_max*7)
        if not self.pad_tools or n == self.n_max:
            return a
        return np.concatenate([a, np.zeros(a.shape[:-1] + ((self.n_max - n) * 7,), a.dtype)], axis=-1)

    def get(self, key):
        ti, ep, cams, t = key
        td = self.tasks[ti]
        cams = list(cams)
        W, C, n = self.W, self.C, td.n
        off, Lep = int(td.ep_offset[ep]), int(td.ep_len[ep])
        raw_ctx = t - self.stride * np.arange(C - 1, -1, -1)
        ctx_pad = raw_ctx < 0
        ctx_t = np.maximum(raw_ctx, 0)
        nv = min(W, Lep - 1 - t)
        valid = np.arange(W) < nv
        fut_t = np.minimum(t + 1 + np.arange(W), Lep - 1)
        act_t = np.minimum(t + np.arange(W), max(Lep - 2, 0))
        rc, rf, ra = off + ctx_t, off + fut_t, off + act_t
        vmask = valid[:, None]
        # ---- labels (clean)
        pose_w = td.pose_w[rc]                                           # (C,n,7)
        pose_cam = td.pose_cam[cams][:, rc]                              # (M,C,n,7)
        T_wc = td.T_wc[ep][cams]                                         # (M,4,4)
        act_cam_raw = td.act_cam[cams][:, ra] * vmask                    # (M,W,n*7)
        act_w_raw = td.act_w[ra] * vmask
        s = td.stats
        act_cam = ((act_cam_raw - s['mean_cam']) / s['std_cam'] * vmask).astype(np.float32) if self.normalize else act_cam_raw
        act_w = ((act_w_raw - s['mean_world']) / s['std_world'] * vmask).astype(np.float32) if self.normalize else act_w_raw
        pose_w_out, pose_cam_out, T_out = pose_w, pose_cam, T_wc
        extra = {}
        if self.noise:
            dq = N.joint_delta_rad(td.jn_off[ep], td.jn_jit[rc])         # (C,n,J)
            pose_w_out = N.perturb_pose_first_order(pose_w, td.jac[rc], dq)
            Tn = np.stack([N.perturb_camera(T_wc[m], td.cn_off[ep, c], td.cn_jit[rc, c]) for m, c in enumerate(cams)])  # (M,C,4,4)
            pose_cam_out = np.stack([L.pose_world_to_cam(pose_w_out, Tn[m]) for m in range(len(cams))])
            T_out = Tn[:, -1]
            extra['joints'] = (td.joints[rc].astype(np.float64) + dq).astype(np.float32)
            extra['joints_clean'] = td.joints[rc]
        item = dict(
            context_pad=ctx_pad, future_valid=valid, action_valid=valid.copy(),
            intrinsics=td.intr[ep][cams], cam_world_from_cam=T_out, cam_world_from_cam_clean=T_wc,
            cam_descriptor=td.desc[ep][cams], cam_heldout=td.cam_heldout[ep][cams],
            tool_pose_cam=pose_cam_out, tool_pose_cam_clean=pose_cam,
            tool_pose_world=pose_w_out, tool_pose_world_clean=pose_w,
            action_cam=act_cam.astype(np.float32), action_cam_raw=act_cam_raw,
            action_world=act_w_raw, action_world_norm=act_w,
            timestamps=td.timestamp[np.concatenate([rc, rf])], progress=td.progress[off + t],
            gripper_state=td.gstate[rc], task_id=np.int64(td.task_id), target_ring=np.int64(td.target_ring[ep]), ep=np.int64(ep), t=np.int64(t),
            cam=np.array(cams, np.int64), context_t=ctx_t.astype(np.int64), future_t=fut_t.astype(np.int64),
            tool_mask=np.arange(self.n_max if self.pad_tools else n) < n, **extra)
        # tool padding to n_max
        for k in ('tool_pose_cam', 'tool_pose_cam_clean'):
            item[k] = self._pad(item[k], 2, n)
        for k in ('tool_pose_world', 'tool_pose_world_clean'):
            item[k] = self._pad(item[k], 1, n)
        item['gripper_state'] = self._pad(item['gripper_state'], 1, n)
        for k in ('action_cam', 'action_cam_raw', 'action_world', 'action_world_norm'):
            item[k] = self._padflat(item[k], n)
        for k in ('joints', 'joints_clean'):
            if k in item:
                item[k] = self._pad(item[k], 1, n)
        if self.load_pixels:
            item['context'] = np.stack([td.frames.read(c, rc) for c in cams])
            item['future'] = np.stack([td.frames.read(c, rf) for c in cams])
        if self.M == 1:
            for k in ('intrinsics', 'cam_world_from_cam', 'cam_world_from_cam_clean', 'cam_descriptor', 'cam_heldout',
                      'tool_pose_cam', 'tool_pose_cam_clean', 'action_cam', 'action_cam_raw', 'cam', 'context', 'future'):
                if k in item:
                    item[k] = item[k][0]
        return {k: torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else torch.as_tensor(v)
                for k, v in item.items()}

    # ---- whole-episode read for grids / video building
    def read_episode_views(self, task, ep, cams=None):
        """uint8 (len(cams), T, 256, 256, 3) channels-last: every frame of the episode for the chosen cameras
        (default all K).  Reads the memmap ('decomp') or the h5 depending on `source`."""
        td = self.tasks[self.task_names.index(task) if isinstance(task, str) else task]
        cams = list(range(td.K)) if cams is None else list(cams)
        rows = td.ep_offset[ep] + np.arange(td.ep_len[ep])
        return np.stack([td.frames.read(c, rows).transpose(0, 2, 3, 1) for c in cams])


# ------------------------------------------------------------------ low-memory batch assembly


def _passthrough(x):
    return x


class StreamingBatches(torch.utils.data.Dataset):
    """Batch-level view of a VantageDataset: `DataLoader(StreamingBatches(ds), batch_size=B, sampler=KeySampler(ds, n), collate_fn=passthrough)` (or `make_loader`).

    The worker allocates the whole batch of frames ONCE in shared memory (uint8 (B[,M],C|W,3,H,W)) and reads every frame straight into its slot with pread, instead of building B per-item
    copies, stacking them (a second copy) and letting the default collate copy them into shared memory (a third). Labels use the ordinary item path and default collate. Same keys and values
    as the default loader.
    """

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        raise TypeError('StreamingBatches is batch-level: use DataLoader(batch_size=..., sampler=...) so that __getitems__ is called')

    def __getitems__(self, keys):
        from torch.utils.data import default_collate
        ds = self.ds
        keys = [k if isinstance(k, tuple) else ds.draw_key(np.random.default_rng([ds.seed, ds.epoch, int(k)])) for k in keys]
        load, ds.load_pixels = ds.load_pixels, False
        try:
            batch = default_collate([ds.get(k) for k in keys])
        finally:
            ds.load_pixels = load
        if not load:
            return batch
        B, M, C, W = len(keys), ds.M, ds.C, ds.W
        td0 = ds.tasks[keys[0][0]]
        H = Wd = 256
        shape = (lambda n: (B, M, n, 3, H, Wd)) if M > 1 else (lambda n: (B, n, 3, H, Wd))
        ctx = torch.empty(shape(C), dtype=torch.uint8).share_memory_(); fut = torch.empty(shape(W), dtype=torch.uint8).share_memory_()
        cn, fn = ctx.numpy(), fut.numpy()
        for b, (ti, ep, cams, t) in enumerate(keys):
            td = ds.tasks[ti]
            off, Lep = int(td.ep_offset[ep]), int(td.ep_len[ep])
            ctx_t = np.maximum(t - ds.stride * np.arange(C - 1, -1, -1), 0)
            fut_t = np.minimum(t + 1 + np.arange(W), Lep - 1)
            for m, c in enumerate(cams):
                td.frames.read_into(c, off + ctx_t, cn[b, m] if M > 1 else cn[b])
                td.frames.read_into(c, off + fut_t, fn[b, m] if M > 1 else fn[b])
        batch['context'], batch['future'] = ctx, fut
        return batch


def make_loader(ds, batch_size, num_samples, seed=0, num_workers=0, prefetch_factor=1, **kw):
    """DataLoader over StreamingBatches with the task-first KeySampler (the low-memory path)."""
    return torch.utils.data.DataLoader(StreamingBatches(ds), batch_size=batch_size, sampler=KeySampler(ds, num_samples, seed=seed), collate_fn=_passthrough,
                                       num_workers=num_workers, prefetch_factor=prefetch_factor if num_workers else None, **kw)


# ------------------------------------------------------------------ photometric augmentation and crops


class PhotometricAug(torch.nn.Module):
    """Photometric-only augmentation on GPU (or CPU) tensors; geometric changes are deliberately absent (no flips).

    x: (..., 3, H, W) uint8 or float in [0,1].  The first `param_dims` dimensions draw independent parameters
    (default 1 = per batch element, shared by every frame/view below it); the output keeps dtype and shape.
    Order: brightness (x*b), contrast about the per-frame mean, saturation about luma, gamma (x**g), gaussian noise.
    """

    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, gamma=0.15, noise_std=0.02, param_dims=1):
        super().__init__()
        self.b, self.c, self.s, self.g, self.noise_std, self.param_dims = brightness, contrast, saturation, gamma, noise_std, param_dims

    def forward(self, x, generator=None):
        is_u8 = x.dtype == torch.uint8
        xf = x.float() / 255.0 if is_u8 else x.float()
        P = x.shape[:self.param_dims]
        shp = P + (1,) * (x.ndim - self.param_dims)
        u = lambda r: (torch.rand(shp, device=x.device, generator=generator) * 2 - 1) * r
        xf = xf * (1 + u(self.b))
        m = xf.mean((-3, -2, -1), keepdim=True)
        xf = ((xf - m) * (1 + u(self.c)) + m).clamp(0, 1)
        w = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(3, 1, 1)
        gray = (xf * w).sum(-3, keepdim=True)
        xf = (gray + (xf - gray) * (1 + u(self.s))).clamp(0, 1)
        xf = xf.clamp_min(1e-6) ** (1 + u(self.g))
        if self.noise_std > 0:
            std = torch.rand(shp, device=x.device, generator=generator) * self.noise_std
            xf = xf + torch.randn(xf.shape, device=x.device, generator=generator) * std
        xf = xf.clamp(0, 1)
        return (xf * 255).round().to(torch.uint8) if is_u8 else xf.to(x.dtype)

    def apply_to_batch(self, batch, generator=None):
        """Apply to batch['context'] and batch['future'] with shared parameters per (batch[, view]); labels untouched."""
        ctx, fut = batch['context'], batch['future']
        c = ctx.shape[-4]
        out = self.forward(torch.cat([ctx, fut], dim=-4), generator)
        new = dict(batch)
        new['context'], new['future'] = out[..., :c, :, :, :], out[..., c:, :, :, :]
        return new


def crop_with_intrinsics(img, K, top, left, height, width, out_size=None):
    """Crop img (..., 3, H, W) to [top:top+height, left:left+width] (optionally resize to out_size=(h, w)).
    Intrinsics (pixel centres at +0.5, so scaling about the image corner): cx -= left, cy -= top, then
    f, c *= scale for a resize.  K: (...,3,3) numpy or torch.  Returns (img, K')."""
    out = img[..., top:top + height, left:left + width]
    Kn = K.clone() if torch.is_tensor(K) else np.array(K, dtype=np.float64, copy=True)
    Kn[..., 0, 2] -= left
    Kn[..., 1, 2] -= top
    if out_size is not None:
        oh, ow = out_size
        sy, sx = oh / height, ow / width
        lead = out.shape[:-3]
        f = out.reshape(-1, 3, height, width)
        dt = f.dtype
        f = torch.nn.functional.interpolate(f.float(), size=(oh, ow), mode='bilinear', align_corners=False,
                                            antialias=(oh < height or ow < width))
        out = (f.round().clamp(0, 255).to(torch.uint8) if dt == torch.uint8 else f.to(dt)).reshape(*lead, 3, oh, ow)
        Kn[..., 0, :] *= sx
        Kn[..., 1, :] *= sy
    return out, Kn


# ------------------------------------------------------------------ adapter for the existing lewam TrajectoryDataset


def _import_lewam():
    root = os.environ.get('LEWAM_ROOT', '')
    if not root or not os.path.isdir(os.path.join(root, 'lewam')):
        raise RuntimeError('to_trajectory_dataset needs a checkout of the LeWAM repository (https://github.com/MinghaoFu/lewam): '
                           'set the LEWAM_ROOT environment variable to its directory (the one that contains the `lewam` package)')
    if root not in sys.path:
        sys.path.append(root)
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:  # gzip frames need no plugin: an empty stand-in satisfies lewam's import
        sys.modules['hdf5plugin'] = types.ModuleType('hdf5plugin')
    from lewam.train import datasets as lw
    return lw


def to_trajectory_dataset(dataset_dir, task, camera=0, split='train', history_len=4, history_stride=1,
                          num_actions=10, num_states=10, frameskip=1, goal_type='none', h_max=10,
                          source='decomp', decomp_dir=None, load_in_ram=False, terminal_state='last'):
    """Existing lewam.train.datasets.TrajectoryDataset over one camera column (actions = z-scored action_cam{camera},
    the same normalisation as lewam.read_actions).  Episodes/cameras are restricted by the named split."""
    lw = _import_lewam()
    h5p = os.path.join(dataset_dir, f'{task}.h5')
    decomp_dir = decomp_dir or os.path.join(dataset_dir, 'decomp')
    frames = lw.load_frames(h5p, [f'pixels_cam{camera}'], source, decomp_dir, load_in_ram)
    with h5py.File(h5p, 'r') as f:
        raw = torch.from_numpy(f[f'action_cam{camera}'][:])
        ep_split, held = f['ep_split'][:], f['cam_heldout'][:].astype(bool)
    mean, std = raw.mean(0), raw.std(0)
    std[std == 0] = 1.0
    actions = ((raw.float() - mean) / std).half()
    frame_starts, ep_starts, ftt = lw.get_start_indices(h5p, frameskip, terminal_state)
    ep_offsets, _ = lw.read_episode_meta(h5p)
    ep_of = torch.from_numpy(np.searchsorted(ep_offsets, ep_starts.numpy()))
    ep_ok, cam_ok = split_eligibility(ep_split, held, split)
    ok = torch.from_numpy(cam_ok[:, camera])[ep_of]
    possible = torch.nonzero(ok).squeeze(1)
    return lw.TrajectoryDataset(frames, actions, frame_starts, ep_starts, ftt, possible, history_len, history_stride,
                                num_actions, num_states, frameskip, goal_type, h_max)

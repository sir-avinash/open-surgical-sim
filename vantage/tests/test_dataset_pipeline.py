"""Dataset round trip on synthetic episodes: assemble -> h5, eval sidecar, index, splits, decompressed copy -> loader windows, clamping,
multi-view groups, splits, noise, samplers, batching and augmentation. Needs torch (the loader); skipped without it."""
import json
import os
import tempfile
import unittest

import h5py
import numpy as np

try:
    import torch
except ImportError:                                  # pragma: no cover
    torch = None

from vantage.dataset import assemble, config as C, labels as L, synthetic

SCHEMA_COLUMNS = ['ep_offset', 'ep_len', 'timestamp', 'progress', 'success', 'tool_pose_world', 'gripper_state', 'gripper_target', 'action_world',
                  'action', 'action_valid', 'action_exec', 'tool_joints', 'tool_jac', 'noise_joint_offset', 'noise_joint_jitter', 'noise_cam_offset',
                  'noise_cam_jitter', 'cam_intrinsics', 'cam_world_from_cam', 'cam_descriptor', 'cam_heldout', 'ep_task_id', 'ep_seed', 'ep_scale',
                  'ep_split', 'ep_target_ring', 'ep_success_strict', 'ep_success_first_t', 'ep_causality_flag', 'ep_oracle', 'ep_rand_json', 'ep_meta_json', 'action_stats']


@unittest.skipIf(torch is None, 'torch is not installed')
class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lengths = synthetic.LENGTH_A
        synthetic.LENGTH_A = [12, 18, 25, 40, 45, 60]                 # shorter episodes than the generator default keep the fixture fast
        eps = synthetic.write_synthetic_dataset(os.path.join(cls.tmp.name, 'eps'), n_eps=10, seed=3)
        cls.dir = os.path.join(cls.tmp.name, 'ds')
        cls.summary = assemble.assemble_dataset(eps, cls.dir, do_decompress=True)
        cls.eps = eps
        from vantage.dataset import loader
        cls.L = loader

    @classmethod
    def tearDownClass(cls):
        synthetic.LENGTH_A = cls.lengths
        cls.tmp.cleanup()

    def h5(self, task='SynthOne'):
        return h5py.File(os.path.join(self.dir, f'{task}.h5'), 'r')

    # ---------------------------------------------------------------- files
    def test_files_exist(self):
        for name in ('SynthOne.h5', 'SynthTwo.h5', 'index.parquet', 'splits.json', 'decomp/SynthOne/meta.json', 'decomp/SynthTwo/pixels_cam9.npy'):
            self.assertTrue(os.path.exists(os.path.join(self.dir, name)), name)

    def test_h5_schema(self):
        with self.h5('SynthTwo') as f:
            for col in SCHEMA_COLUMNS:
                self.assertIn(col, f, col)
            self.assertEqual((f.attrs['task'], int(f.attrs['n_tools']), int(f.attrs['n_cams']), f.attrs['schema']), ('SynthTwo', 2, 10, assemble.SCHEMA))
            N, E, K = f['pixels_cam0'].shape[0], f['ep_len'].shape[0], 10
            self.assertEqual(f['pixels_cam0'].shape[1:], (256, 256, 3)); self.assertEqual(f['pixels_cam9'].dtype, np.uint8)
            self.assertEqual(f['tool_pose_world'].shape, (N, 2, 7)); self.assertEqual(f['tool_pose_world'].dtype, np.float64)
            self.assertEqual(f['action_world'].shape, (N, 14)); self.assertEqual(f['action_world'].dtype, np.float64)
            self.assertEqual(f['tool_jac'].shape, (N, 2, 6, 6)); self.assertEqual(f['cam_world_from_cam'].shape, (E, K, 4, 4))
            self.assertEqual(f['noise_cam_jitter'].shape, (N, K, 3)); self.assertEqual(f['cam_descriptor'].shape, (E, K, 6))
            self.assertEqual(int(f['ep_len'][:].sum()), N)
            self.assertTrue(np.array_equal(f['ep_offset'][:], np.r_[0, np.cumsum(f['ep_len'][:])[:-1]]))
            self.assertTrue(np.array_equal(f['action'][:], f['action_cam0'][:]))
            for c in ('action_cam0', 'tool_pose_cam9'):
                self.assertIn(c, f)

    def test_frames_per_episode_are_two_actions_plus_one_at_ten_hertz(self):
        with self.h5() as f:
            for e in range(len(f['ep_len'])):
                n, o = int(f['ep_len'][e]), int(f['ep_offset'][e])
                self.assertEqual(n % 2, 1)
                ts = f['timestamp'][o:o + n]
                self.assertTrue(np.allclose(np.diff(ts), .1, atol=1e-6)); self.assertAlmostEqual(float(f['progress'][o + n - 1]), 1., places=6)
                self.assertFalse(bool(f['action_valid'][o + n - 1])); self.assertTrue(f['action_valid'][o:o + n - 1].all())
                self.assertTrue((f['action_world'][o + n - 1] == 0).all())

    def test_camera_labels_agree_with_world_labels(self):
        with self.h5('SynthTwo') as f:
            e = 1; o, n = int(f['ep_offset'][e]), int(f['ep_len'][e])
            T = f['cam_world_from_cam'][e]
            for k in (0, 7):
                pc = f[f'tool_pose_cam{k}'][o:o + n]
                expect = L.pose_world_to_cam(f['tool_pose_world'][o:o + n], T[k])
                self.assertTrue(np.allclose(pc, expect, atol=1e-6))
                self.assertTrue(np.allclose(f[f'action_cam{k}'][o:o + n], L.actions_from_poses(f['tool_pose_world'][o:o + n], f['gripper_target'][o:o + n], T[k], dtype=np.float64), atol=1e-9))

    def test_action_statistics_are_over_train_episodes_only(self):
        with self.h5() as f:
            train = f['ep_split'][:] == 0
            rows = np.concatenate([np.arange(f['ep_offset'][e], f['ep_offset'][e] + f['ep_len'][e] - 1) for e in np.flatnonzero(train)])
            self.assertTrue(np.allclose(f['action_stats/mean_world'][:], f['action_world'][:][rows].mean(0), atol=1e-4))
            self.assertTrue((f['action_stats/std_world'][:] >= assemble.STD_FLOOR).all())

    def test_decompressed_copy_equals_the_h5_pixels_channels_first(self):
        with self.h5() as f:
            npy = np.load(os.path.join(self.dir, 'decomp', 'SynthOne', 'pixels_cam2.npy'), mmap_mode='r')
            self.assertEqual(npy.shape, (f['pixels_cam2'].shape[0], 3, 256, 256))
            for r in (0, 17, f['pixels_cam2'].shape[0] - 1):
                self.assertTrue(np.array_equal(npy[r], f['pixels_cam2'][r].transpose(2, 0, 1)))
        meta = json.load(open(os.path.join(self.dir, 'decomp', 'SynthOne', 'meta.json')))
        self.assertEqual(sorted(meta['views']), [f'pixels_cam{k}' for k in range(4)])

    def test_eval_sidecar_only_holds_test_episodes(self):
        p = os.path.join(self.dir, 'SynthOne_eval.h5')
        self.assertTrue(os.path.exists(p))
        with h5py.File(p, 'r') as e, self.h5() as f:
            self.assertTrue((f['ep_split'][:][e['ep_index'][:]] == 2).all())
            self.assertIn('depth_cam0', e); self.assertIn('obj_pos_world', e)

    def test_index_parquet_counts_and_flags(self):
        import pandas as pd
        df = pd.read_parquet(os.path.join(self.dir, 'index.parquet'))
        for task in ('SynthOne', 'SynthTwo'):
            with self.h5(task) as f:
                d = df[df.task == task]
                self.assertEqual(len(d), int((f['ep_len'][:] - 1).sum()) * f['cam_heldout'].shape[1])
                self.assertEqual(int(d.duplicated(['ep', 'cam', 't']).sum()), 0)
                self.assertTrue((d.n_future == d.ep_len - 1 - d.t).all())
                self.assertTrue(((d.n_future >= 10) == d.full10).all() and ((d.n_future >= 50) == d.full50).all())
                self.assertTrue((d.row.to_numpy() == f['ep_offset'][:][d.ep.to_numpy()] + d.t.to_numpy()).all())

    def test_splits_json(self):
        doc = json.load(open(os.path.join(self.dir, 'splits.json')))
        self.assertEqual(set(doc['tasks']), {'SynthOne', 'SynthTwo'})
        t = doc['tasks']['SynthTwo']
        self.assertEqual(len(t['episodes']), 10)
        self.assertTrue(all(e['split'] in (0, 1, 2) and e['ep_len'] % 2 == 1 for e in t['episodes']))
        self.assertTrue(t['heldout_descriptors'])

    def test_assembly_refuses_to_overwrite(self):
        with self.assertRaises(FileExistsError):
            assemble.assemble_dataset(self.eps, self.dir, do_decompress=False)

    def test_scan_rejects_bad_episode_shapes(self):
        path = os.path.join(self.eps['SynthOne'], 'ep000.npz')
        z = dict(np.load(path, allow_pickle=False))
        z['tool_pose_world'] = z['tool_pose_world'][:-1]
        bad = os.path.join(self.tmp.name, 'bad.npz')
        np.savez(bad, **z)
        with self.assertRaises(ValueError):
            assemble.scan_episode(bad)

    # ---------------------------------------------------------------- loader
    def ds(self, **kw):
        kw.setdefault('source', 'h5'); kw.setdefault('split', 'all'); kw.setdefault('W', 10); kw.setdefault('views', 1)
        return self.L.VantageDataset(self.dir, tasks=kw.pop('tasks', ['SynthOne']), **kw)

    def test_window_alignment_and_clamping(self):
        ds = self.ds(W=50, require_full=False, context=3, context_stride=2)
        td = ds.tasks[0]
        for e in range(len(td.ep_len)):
            Lep = int(td.ep_len[e]); off = int(td.ep_offset[e])
            for t in (0, 1, Lep - 3, Lep - 2):
                it = ds.get((0, e, (0,), t))
                nv = min(50, Lep - 1 - t)
                self.assertEqual(int(it['future_valid'].sum()), nv)
                self.assertTrue(it['future_valid'][:nv].all() and not it['future_valid'][nv:].any())
                ft = it['future_t'].numpy()
                self.assertTrue(np.array_equal(ft[:nv], t + 1 + np.arange(nv)))
                self.assertTrue((ft[nv:] == Lep - 1).all())                           # frames past the end repeat the last frame
                self.assertTrue(it['action_cam'][nv:].abs().sum() == 0)               # and carry no action
                ct = it['context_t'].numpy()
                self.assertTrue(((ct >= 0) & (ct <= t)).all())
                self.assertEqual(it['context_pad'].tolist(), (t - 2 * np.arange(2, -1, -1) < 0).tolist())
                self.assertEqual(float(it['progress']), float(td.progress[off + t]))

    def test_pixels_match_an_independent_h5_read(self):
        ds = self.ds(W=10, context=2, source='decomp')
        e, t = 1, 3
        it = ds.get((0, e, (2,), t))
        with self.h5() as f:
            o = int(f['ep_offset'][e])
            self.assertTrue(np.array_equal(it['context'][-1].numpy(), f['pixels_cam2'][o + t].transpose(2, 0, 1)))
            self.assertTrue(np.array_equal(it['future'][0].numpy(), f['pixels_cam2'][o + t + 1].transpose(2, 0, 1)))
            self.assertTrue(np.array_equal(it['context'][0].numpy(), f['pixels_cam2'][o + t - 1].transpose(2, 0, 1)))
        for src in ('h5', 'decomp'):
            self.assertTrue(torch.equal(self.ds(source=src, context=2).get((0, e, (2,), t))['future'], it['future']))

    def test_require_full_limits_the_start_times(self):
        full, loose = self.ds(W=50, require_full=True), self.ds(W=50, require_full=False)
        self.assertLess(full.n_eligible, loose.n_eligible)
        rng = np.random.default_rng(0)
        for _ in range(200):
            ti, e, cams, t = full.draw_key(rng)
            self.assertLessEqual(t, int(full.tasks[ti].ep_len[e]) - 1 - 50)

    def test_multi_view_group_shares_world_labels(self):
        ds = self.ds(tasks=['SynthTwo'], views=4, W=10)
        rng = np.random.default_rng(1)
        for _ in range(20):
            it = ds.get(ds.draw_key(rng))
            self.assertEqual(it['future'].shape[:2], (4, 10)); self.assertEqual(len(set(it['cam'].tolist())), 4)
            self.assertEqual(it['intrinsics'].shape, (4, 3, 3)); self.assertEqual(it['tool_pose_cam'].shape[0], 4)
            self.assertEqual(it['action_world'].shape, (10, 14))             # one world action chunk for the whole group
        with self.assertRaises(ValueError):
            self.ds(tasks=['SynthTwo'], views=11, split='train')

    def test_items_carry_the_target_ring_and_synthetic_data_have_none(self):
        it = self.ds(tasks=['SynthTwo'], views=1, W=5).get((0, 1, (0,), 2))
        self.assertEqual(int(it['target_ring']), -1)                                  # `ep_target_ring` is -1 outside NeedleRings
        import h5py
        with h5py.File(os.path.join(self.dir, 'SynthTwo.h5'), 'r') as f:
            self.assertEqual(f['ep_target_ring'].dtype, np.int16); self.assertTrue((f['ep_target_ring'][:] == -1).all())

    def test_camera_frame_actions_differ_between_views_but_agree_in_world(self):
        ds = self.ds(tasks=['SynthTwo'], views=2, W=10, normalize=False)
        it = ds.get((0, 1, (0, 5), 2))
        a, b = it['action_cam_raw'][0], it['action_cam_raw'][1]
        self.assertFalse(torch.allclose(a, b))
        T = it['cam_world_from_cam'].numpy()
        for k in range(2):
            R_cw = T[k][:3, :3].T
            self.assertTrue(np.allclose(it['action_cam_raw'][k][:, :3].numpy(), it['action_world'][:, :3].numpy() @ R_cw.T, atol=1e-4))

    def test_split_eligibility_table(self):
        sp = np.array([0, 0, 1, 2]); held = np.array([[0, 1], [0, 0], [0, 1], [1, 0]], bool)
        expected = {'train': ([1, 1, 0, 0], [[0, 0], [0, 0], [0, 0], [0, 0]]), 'val': ([0, 0, 1, 0], None), 'test_ep': ([0, 0, 0, 1], None)}
        e, c = self.L.split_eligibility(sp, held, 'train')
        self.assertEqual(e.tolist(), [True, True, False, False]); self.assertEqual(c.tolist(), [[True, False], [True, True], [False, False], [False, False]])
        e, c = self.L.split_eligibility(sp, held, 'test_cam')
        self.assertEqual(e.tolist(), [True, True, True, False]); self.assertEqual(c.tolist(), [[False, True], [False, False], [False, True], [False, False]])
        e, c = self.L.split_eligibility(sp, held, 'test_ep_cam')
        self.assertEqual((e.tolist(), c.tolist()), ([False, False, False, True], [[False, False], [False, False], [False, False], [True, False]]))
        with self.assertRaises(ValueError):
            self.L.split_eligibility(sp, held, 'nope')

    def test_loader_never_serves_test_episodes_or_heldout_cameras_in_train(self):
        ds = self.ds(split='train', W=10)
        td = ds.tasks[0]; rng = np.random.default_rng(2)
        for _ in range(300):
            ti, e, cams, t = ds.draw_key(rng)
            self.assertEqual(int(td.ep_split[e]), 0)
            self.assertFalse(td.cam_heldout[e][list(cams)].any())

    def test_noise_perturbs_state_labels_but_keeps_clean_labels_and_actions(self):
        clean = self.ds(noise=False, context=2).get((0, 1, (0,), 3))
        noisy = self.ds(noise=True, context=2).get((0, 1, (0,), 3))
        self.assertTrue(torch.equal(clean['tool_pose_world'], noisy['tool_pose_world_clean']))
        self.assertTrue(torch.equal(noisy['tool_pose_cam_clean'], clean['tool_pose_cam']))
        self.assertFalse(torch.equal(noisy['tool_pose_world'], clean['tool_pose_world']))
        self.assertTrue(torch.equal(noisy['action_cam'], clean['action_cam']))
        self.assertLess(float((noisy['tool_pose_world'][..., :3] - clean['tool_pose_world'][..., :3]).abs().max()), 20.)     # millimetres from < 1 degree of joint noise
        self.assertIn('joints', noisy); self.assertNotIn('joints', clean)

    def test_key_sampler_is_task_first_and_deterministic(self):
        ds = self.ds(tasks=['SynthOne', 'SynthTwo'], split='all', W=10)
        a, b = list(self.L.KeySampler(ds, 400, seed=3)), list(self.L.KeySampler(ds, 400, seed=3))
        self.assertEqual(a, b)
        self.assertNotEqual(a, list(self.L.KeySampler(ds, 400, seed=4)))
        freq = np.bincount([k[0] for k in a], minlength=2) / 400
        self.assertTrue(np.allclose(freq, .5, atol=.1))
        s = self.L.KeySampler(ds, 10, seed=3); s.set_epoch(1)
        self.assertNotEqual(list(s), a[:10])

    def test_streaming_batches_equal_the_default_path(self):
        ds = self.ds(tasks=['SynthTwo'], views=2, W=10, context=2, source='decomp')
        keys = list(self.L.KeySampler(ds, 6, seed=0))
        stream = self.L.StreamingBatches(ds)
        got = stream.__getitems__(keys)
        want = torch.utils.data.default_collate([ds.get(k) for k in keys])
        self.assertEqual(set(got), set(want))
        for k in want:
            self.assertTrue(torch.equal(got[k], want[k]), k)

    def test_make_loader_yields_batches(self):
        ds = self.ds(tasks=['SynthOne'], W=10, context=2, source='decomp')
        batch = next(iter(self.L.make_loader(ds, batch_size=4, num_samples=8)))
        self.assertEqual(batch['future'].shape, (4, 10, 3, 256, 256)); self.assertEqual(batch['context'].dtype, torch.uint8)

    def test_read_episode_views_is_channels_last(self):
        ds = self.ds(tasks=['SynthOne'], W=10)
        v = ds.read_episode_views('SynthOne', 0, cams=[0, 3])
        self.assertEqual(v.shape, (2, int(ds.tasks[0].ep_len[0]), 256, 256, 3))

    def test_adapter_needs_lewam_root(self):
        old = os.environ.pop('LEWAM_ROOT', None)
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.L.to_trajectory_dataset(self.dir, 'SynthOne')
            self.assertIn('LEWAM_ROOT', str(cm.exception))
        finally:
            if old is not None:
                os.environ['LEWAM_ROOT'] = old


@unittest.skipIf(torch is None, 'torch is not installed')
class AugmentationAndCrops(unittest.TestCase):
    def setUp(self):
        from vantage.dataset import loader
        self.L = loader

    def test_photometric_aug_keeps_shape_dtype_and_changes_pixels(self):
        x = torch.randint(0, 255, (2, 3, 3, 16, 16), dtype=torch.uint8)
        out = self.L.PhotometricAug()(x, generator=torch.Generator().manual_seed(0))
        self.assertEqual((out.shape, out.dtype), (x.shape, torch.uint8)); self.assertFalse(torch.equal(out, x))
        same = self.L.PhotometricAug()(x, generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(out, same))

    def test_photometric_aug_never_flips(self):
        x = torch.zeros(1, 3, 3, 8, 8, dtype=torch.uint8); x[..., :, :4] = 200
        out = self.L.PhotometricAug(noise_std=0.)(x)
        self.assertGreater(float(out[..., :4].float().mean()), float(out[..., 4:].float().mean()))

    def test_apply_to_batch_shares_parameters_between_context_and_future(self):
        batch = dict(context=torch.full((2, 3, 3, 8, 8), 100, dtype=torch.uint8), future=torch.full((2, 5, 3, 8, 8), 100, dtype=torch.uint8), other=1)
        out = self.L.PhotometricAug(noise_std=0.).apply_to_batch(batch, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(out['context'][:, 0], out['future'][:, 0])); self.assertEqual(out['other'], 1)

    def test_crop_with_intrinsics_moves_the_principal_point_exactly(self):
        K = np.array([[200., 0, 128], [0, 200., 128], [0, 0, 1]])
        img = torch.zeros(3, 256, 256, dtype=torch.uint8)
        out, Kc = self.L.crop_with_intrinsics(img, K, top=10, left=30, height=100, width=120)
        self.assertEqual(out.shape, (3, 100, 120)); self.assertEqual((Kc[0, 2], Kc[1, 2], Kc[0, 0]), (98., 118., 200.))
        out2, Kr = self.L.crop_with_intrinsics(img, K, 0, 0, 128, 128, out_size=(64, 64))
        self.assertEqual(out2.shape, (3, 64, 64)); self.assertEqual((Kr[0, 0], Kr[0, 2]), (100., 64.))
        X = np.array([.1, -.05, 1.])                                              # a point projects to the same place in the cropped image
        uv = (K @ X)[:2] / X[2]
        uvc = (Kc @ X)[:2] / X[2]
        self.assertTrue(np.allclose(uvc, uv - [30, 10]))


if __name__ == '__main__':
    unittest.main()

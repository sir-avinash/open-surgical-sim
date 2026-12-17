"""The dataset validators and the grid tool, run on constructed inputs: marker renders with known geometry, synthetic datasets, and pure helpers."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

try:
    import torch  # noqa: F401
except ImportError:                                  # pragma: no cover
    torch = None

from vantage.dataset import assemble, cameras as CM, config as C, synthetic
from vantage.scripts import validate_toy_dataset as vd, validate_toy_geometry as vg, validate_toy_rules as vr

S = 5.0


def run_main(module, argv):
    out = io.StringIO()
    with mock.patch.object(sys, 'argv', ['prog'] + argv), redirect_stdout(out):
        module.main()
    return out.getvalue()


def marker_file(path, rotation_error_deg=0., T_frames=6):
    """A marker npz: K = 4 cameras around a tool moving along a line, an emissive disc rendered at every projected tip.
    `rotation_error_deg` perturbs the STORED extrinsics (the rendered discs stay where the true cameras put them)."""
    rng = np.random.default_rng(0)
    tip_sim = np.array([2.7, 0., 3.5]) + np.outer(np.linspace(0, 1, T_frames), [.06, .04, .02])
    pts = tip_sim[:, None] + rng.uniform(-.02, .02, (T_frames, 5, 3))
    cams, _ = CM.sample_cameras(pts.reshape(-1, 3), 0., seed=5, k=4, n_heldout=1)
    K = np.stack([CM.labels_for(c)[0] for c in cams]); Tm = np.stack([CM.labels_for(c)[1] for c in cams])
    tool = np.zeros((T_frames, 1, 7)); tool[:, 0, :3] = tip_sim / S * 1000.; tool[:, 0, 6] = 1.
    pix = np.zeros((4, T_frames, 256, 256, 3), np.uint8)
    for k in range(4):
        for j in range(T_frames):
            uv, z = vg.project(K[k], Tm[k], tool[j, 0, :3])
            rad = K[k, 0, 0] * (vg.R_MARK / S * 1000.) / z
            cv2.circle(pix[k, j], (int(round(uv[0] - .5)), int(round(uv[1] - .5))), max(int(round(rad)), 2), (0, 255, 0), -1)
    Ts = Tm.copy()
    if rotation_error_deg:
        for k in range(4):
            Ts[k, :3, :3] = Rotation.from_rotvec(np.radians([rotation_error_deg, 0, 0])).as_matrix() @ Tm[k, :3, :3]
    np.savez(path, pixels=pix, cam_intrinsics=K, cam_world_from_cam=Ts, tool_pose_world=tool)


class GeometryValidator(unittest.TestCase):
    def run_on(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'markers'))
            marker_file(os.path.join(d, 'markers', 'ep000.npz'), **kw)
            run_main(vg, ['--dataset-dir', d, '--out', os.path.join(d, 'g.json')])
            return json.load(open(os.path.join(d, 'g.json')))

    def test_exact_labels_pass_reprojection_triangulation_and_visibility(self):
        res = self.run_on()
        self.assertTrue(res['G1']['pass'], res['G1'])
        self.assertLessEqual(res['G1']['worst_median_px'], C.THRESHOLDS['tip_reproj_median_px'])
        self.assertTrue(res['G2']['pass'], res['G2'])
        self.assertTrue(res['G3']['pass'], res['G3'])

    def test_too_few_marker_frames_give_insufficient_samples_not_a_verdict(self):
        res = self.run_on(T_frames=4)                                  # at most 4 matches per camera: below the 5 a camera needs before it is judged
        self.assertEqual(res['G1']['verdict'], 'insufficient_samples')
        self.assertIsNone(res['G1']['pass'])
        self.assertEqual(res['G1']['cameras_judged'], 0); self.assertEqual(res['G1']['min_matches'], C.G1_MIN_MATCHES)
        self.assertIn('marker frames', res['G1']['note'])
        self.assertTrue(res['G3']['pass'])                             # the other checks still report

    def test_five_marker_frames_are_enough_to_judge_a_camera(self):
        res = self.run_on(T_frames=C.G1_MIN_MATCHES)
        self.assertEqual(res['G1']['verdict'], 'pass'); self.assertTrue(res['G1']['pass'])

    def test_wrong_extrinsics_are_caught(self):
        res = self.run_on(rotation_error_deg=3.)
        self.assertFalse(res['G1']['pass'] and res['G2']['pass'])

    def test_pure_helpers(self):
        K = np.array([[200., 0, 128], [0, 200., 128], [0, 0, 1]])
        T = np.eye(4); T[:3, 3] = [0, 0, -1000.]
        uv, z = vg.project(K, T, np.array([0., 0., 0.]))
        self.assertTrue(np.allclose(uv, [128, 128])); self.assertAlmostEqual(float(z), 1000.)
        img = np.zeros((20, 20, 3), np.uint8); img[5:9, 5:9] = (0, 255, 0); img[12:14, 12:14] = (255, 255, 255)
        dets = vg.detect(img)
        self.assertEqual(len(dets), 1); self.assertEqual(dets[0][1], 16)
        Ks = [K, K]; Ts = [T, np.eye(4)]
        Ts[1][:3, :3] = Rotation.from_euler('y', np.pi / 2).as_matrix(); Ts[1][:3, 3] = [-1000., 0, 0]
        X = np.array([10., 20., 30.])
        uvs = [vg.project(k, t, X)[0] for k, t in zip(Ks, Ts)]
        self.assertTrue(np.allclose(vg.triangulate(Ks, Ts, uvs), X, atol=1e-6))


class G1Verdict(unittest.TestCase):
    th = C.THRESHOLDS

    @staticmethod
    def cam(n, med, p95):
        return {'n_unoccluded': n, 'median_px': med, 'p95_px': p95}

    def test_thresholds_are_the_registered_ones(self):
        self.assertEqual((self.th['tip_reproj_median_px'], self.th['tip_reproj_p95_px'], C.G1_MIN_MATCHES), (1.0, 2.5, 5))

    def test_boundaries_are_inclusive_and_just_outside_fails(self):
        v = lambda med, p95: vg.g1_verdict([self.cam(8, med, p95)], self.th)
        self.assertEqual(v(1.0, 2.5)['verdict'], 'pass')
        self.assertEqual(v(1.0 + 1e-9, 2.5)['verdict'], 'fail')
        self.assertEqual(v(1.0, 2.5 + 1e-9)['verdict'], 'fail')
        self.assertIs(v(1.0, 2.5)['pass'], True); self.assertIs(v(2.0, 2.5)['pass'], False)

    def test_only_cameras_with_enough_matches_are_judged(self):
        res = vg.g1_verdict([self.cam(5, .4, 1.), self.cam(4, 9., 30.), self.cam(0, None, None)], self.th)
        self.assertEqual((res['verdict'], res['cameras_judged'], res['cameras_checked'], res['cameras_with_data']), ('pass', 1, 3, 2))
        self.assertEqual(res['worst_median_px'], 9.)                    # reported over every camera with data, judged or not
        self.assertEqual(vg.g1_verdict([self.cam(5, .4, 1.), self.cam(6, 1.2, 1.)], self.th)['verdict'], 'fail')

    def test_no_judgeable_camera_is_neither_pass_nor_fail(self):
        for cams in ([], [self.cam(0, None, None)], [self.cam(4, .1, .1)] * 5):
            res = vg.g1_verdict(cams, self.th)
            self.assertEqual(res['verdict'], 'insufficient_samples'); self.assertIsNone(res['pass'])
        self.assertEqual(vg.g1_verdict([self.cam(2, .1, .1)], self.th, min_matches=2)['verdict'], 'pass')


class MarkerStride(unittest.TestCase):
    def test_long_episodes_keep_the_stride_of_five(self):
        for n in (100, 101, 250, 1000):
            self.assertEqual(C.marker_stride(n), 5)

    def test_short_episodes_get_a_shorter_stride_with_enough_marker_frames(self):
        self.assertEqual([C.marker_stride(n) for n in (1, 21, 39, 40, 41, 60, 80, 99)], [1, 1, 1, 2, 2, 3, 4, 4])
        for n in range(21, 400):
            frames = len(range(0, n, C.marker_stride(n)))
            self.assertGreaterEqual(frames, min(n, C.MARKER_MIN_FRAMES), n)             # at least ~20 marker frames (every frame below that)

    def test_a_21_frame_episode_now_yields_21_marker_frames_instead_of_5(self):
        self.assertEqual(len(range(0, 21, 5)), 5)                       # the old fixed stride
        self.assertEqual(len(range(0, 21, C.marker_stride(21))), 21)

    def test_the_generator_uses_it(self):
        import inspect
        from vantage.scripts import generate_toy_dataset as gen
        self.assertIn('C.marker_stride(full)', inspect.getsource(gen))


class RawValidatorHelpers(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = vd.wilson(12, 12)
        self.assertAlmostEqual(lo, .758, places=2); self.assertAlmostEqual(hi, 1., places=2)
        lo, hi = vd.wilson(10, 12)
        self.assertAlmostEqual(lo, .552, places=2); self.assertAlmostEqual(hi, .953, places=2)
        self.assertEqual(vd.wilson(0, 0), (None, None))

    def test_contrast_rule(self):
        self.assertTrue(vr.contrast_ok((.02, .02, .02), (.8, .8, .8)))                     # luminance ratio
        self.assertFalse(vr.contrast_ok((.5, .2, .2), (.5, .21, .2)))                      # similar colour and brightness
        self.assertTrue(vr.contrast_ok((.5, .1, .1), (.1, .5, .1), ratio=10.))             # saturated pair far apart in hue
        self.assertAlmostEqual(vr.lum([1, 1, 1]), 1., places=6)


@unittest.skipIf(torch is None, 'torch is not installed')
class FormatValidatorAndGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lengths = synthetic.LENGTH_A
        synthetic.LENGTH_A = [12, 18, 25, 40, 45, 60]
        cls.eps_dir = os.path.join(cls.tmp.name, 'eps')
        eps = synthetic.write_synthetic_dataset(cls.eps_dir, n_eps=10, seed=2)
        cls.ds = os.path.join(cls.tmp.name, 'ds')
        with redirect_stdout(io.StringIO()):
            assemble.assemble_dataset(eps, cls.ds, do_decompress=True)

    @classmethod
    def tearDownClass(cls):
        synthetic.LENGTH_A = cls.lengths
        cls.tmp.cleanup()

    def test_format_checks_pass_on_a_correct_dataset(self):
        from vantage.scripts import validate_toy_format as vf
        out = os.path.join(self.tmp.name, 'format.json')
        run_main(vf, ['--dataset-dir', self.ds, '--synthetic', '--skip-bench', '--only', 'F2,F7,F8,F12', '--out', out])
        doc = json.load(open(out))
        self.assertEqual({k: v for k, v in doc['summary'].items() if v is not None}, {k: True for k in ('F2', 'F7', 'F8', 'F12')})
        self.assertEqual(doc['summary']['F5'], None)

    def test_a_corrupted_label_is_caught(self):
        import h5py
        from vantage.scripts import validate_toy_format as vf
        bad = os.path.join(self.tmp.name, 'bad'); shutil.copytree(self.ds, bad)
        with h5py.File(os.path.join(bad, 'SynthOne.h5'), 'r+') as f:
            f['tool_pose_cam1'][5, 0, 0] += .5
        out = os.path.join(self.tmp.name, 'bad.json')
        run_main(vf, ['--dataset-dir', bad, '--synthetic', '--skip-bench', '--only', 'F2', '--out', out])
        self.assertFalse(json.load(open(out))['summary']['F2'])

    def test_f7_runs_on_a_dataset_of_a_single_short_episode(self):
        # rng.choice(N, 200, replace=False) used to raise when the dataset has fewer than 200 frames
        from vantage.scripts import validate_toy_format as vf
        old = synthetic.LENGTH_A
        synthetic.LENGTH_A = [12]
        try:
            eps = synthetic.write_synthetic_dataset(os.path.join(self.tmp.name, 'one_eps'), n_eps=1, seed=4, tasks=['SynthOne'])
            one = os.path.join(self.tmp.name, 'one')
            with redirect_stdout(io.StringIO()):
                assemble.assemble_dataset(eps, one, do_decompress=True)
        finally:
            synthetic.LENGTH_A = old
        ds = vf.DS(one)
        self.assertLess(int(ds.h5['SynthOne']['ep_len'][:].sum()), 200)
        res = vf.f7(ds, np.random.default_rng(0))
        self.assertTrue(res['pass'], res); self.assertEqual(res['n_violations'], 0)
        out = os.path.join(self.tmp.name, 'one.json')
        run_main(vf, ['--dataset-dir', one, '--synthetic', '--skip-bench', '--only', 'F7', '--out', out])
        self.assertTrue(json.load(open(out))['summary']['F7'])

    _small_ids = __import__('itertools').count()

    def small_dataset(self, n_eps):
        old = synthetic.LENGTH_A
        synthetic.LENGTH_A = [12, 18]
        try:
            eps = synthetic.write_synthetic_dataset(os.path.join(self.tmp.name, f'small_eps{n_eps}_{next(self._small_ids)}'), n_eps=n_eps, seed=6, tasks=['SynthOne'])
            out = os.path.join(self.tmp.name, f'small{n_eps}_{next(self._small_ids)}')       # several tests build one: never reuse a directory
            with redirect_stdout(io.StringIO()):
                assemble.assemble_dataset(eps, out, do_decompress=True)
        finally:
            synthetic.LENGTH_A = old
        return out

    def test_f12_reports_splits_a_small_dataset_does_not_have_instead_of_crashing(self):
        # two episodes are both train: there is no val and no test episode, and the loader refuses an empty split
        from vantage.scripts import validate_toy_format as vf
        ds = vf.DS(self.small_dataset(2))
        res = vf.f12(ds, vf.load_modules(), np.random.default_rng(0))
        self.assertTrue(res['pass'], res)
        self.assertIn('val', res['empty_splits']); self.assertIn('test_ep', res['empty_splits'])
        self.assertNotIn('train', res['empty_splits'])
        self.assertTrue(res['splits']['val']['empty'])
        self.assertGreater(res['splits']['train']['draws'], 0)

    def test_f12_on_a_dataset_with_every_split_has_no_empty_split(self):
        from vantage.scripts import validate_toy_format as vf
        res = vf.f12(vf.DS(self.ds), vf.load_modules(), np.random.default_rng(0))
        self.assertEqual(res['empty_splits'], []); self.assertTrue(res['pass'])

    def test_grid_tool_skips_sheet_episodes_a_small_dataset_does_not_have(self):
        if shutil.which('ffmpeg') is None:
            self.skipTest('ffmpeg is not installed')
        from vantage.scripts import make_toy_grid as mg
        out = os.path.join(self.tmp.name, 'grid_small')
        run_main(mg, ['--dataset-dir', self.small_dataset(2), '--out-dir', out, '--tasks', 'SynthOne', '--tile', '32'])      # default --sheet-eps is 0,3,5,8
        self.assertTrue(os.path.exists(os.path.join(out, 'toy_grid_ep0.mp4')))
        self.assertTrue(any(n.startswith('contact_') for n in os.listdir(out)))

    def test_a_crashing_check_is_reported_and_the_other_checks_still_run(self):
        from vantage.scripts import validate_toy_format as vf
        out = os.path.join(self.tmp.name, 'crash.json')
        with mock.patch.object(vf, 'f8', side_effect=RuntimeError('boom')):
            run_main(vf, ['--dataset-dir', self.ds, '--synthetic', '--skip-bench', '--only', 'F7,F8', '--out', out])
        doc = json.load(open(out))
        self.assertIs(doc['summary']['F8'], False); self.assertEqual(doc['checks']['F8']['status'], 'error'); self.assertIn('boom', doc['checks']['F8']['error'])
        self.assertIs(doc['summary']['F7'], True)

    def test_a_corrupted_decompressed_frame_is_still_caught_by_f7(self):
        from vantage.scripts import validate_toy_format as vf
        bad = os.path.join(self.tmp.name, 'bad7'); shutil.copytree(self.ds, bad)
        path = os.path.join(bad, 'decomp', 'SynthOne', 'pixels_cam0.npy')
        mm = np.load(path, mmap_mode='r+'); mm[:] = 255 - mm[:]; mm.flush(); del mm
        self.assertFalse(vf.f7(vf.DS(bad), np.random.default_rng(0))['pass'])

    def test_missing_lewam_skips_the_adapter_check_instead_of_failing(self):
        from vantage.scripts import validate_toy_format as vf
        os.environ.pop('LEWAM_ROOT', None)
        ds = vf.DS(self.ds)
        res = vf.f6(ds, vf.load_modules())
        self.assertIsNone(res['pass']); self.assertIn('LEWAM_ROOT', res['status'])

    def test_grid_tool_writes_video_still_sheets_and_spread(self):
        if shutil.which('ffmpeg') is None:
            self.skipTest('ffmpeg is not installed')
        from vantage.scripts import make_toy_grid as mg
        out = os.path.join(self.tmp.name, 'grid')
        run_main(mg, ['--dataset-dir', self.ds, '--out-dir', out, '--tasks', 'SynthOne,SynthTwo', '--sheet-eps', '0,1', '--tile', '32'])
        names = sorted(os.listdir(out))
        self.assertIn('toy_grid_ep0.mp4', names); self.assertIn('grid_info.json', names); self.assertTrue(any(n.endswith('.png') for n in names))
        self.assertGreater(os.path.getsize(os.path.join(out, 'toy_grid_ep0.mp4')), 1000)
        info = json.load(open(os.path.join(out, 'grid_info.json')))
        self.assertTrue(info)


if __name__ == '__main__':
    unittest.main()

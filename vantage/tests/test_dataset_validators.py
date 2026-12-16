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


def marker_file(path, rotation_error_deg=0.):
    """A marker npz: K = 4 cameras around a tool moving along a line, an emissive disc rendered at every projected tip.
    `rotation_error_deg` perturbs the STORED extrinsics (the rendered discs stay where the true cameras put them)."""
    rng = np.random.default_rng(0)
    T_frames = 6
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

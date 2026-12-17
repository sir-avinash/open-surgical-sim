"""The parts of vantage.dataset.render that need no Isaac Sim: appearance contrast, texture generation, the exposure rule (luminance of the
reference card, rejection loop with a stand-in hub), segmentation-id mapping, and the marker geometry the geometry validator uses.
Stage building, material binding, light placement and the replicator render loop need the simulator and are exercised by `python -m vantage generate`."""
import colorsys
import os
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from vantage.dataset import cameras as CM, config as C, randomize as RZ, render as RD
from vantage.scripts import validate_toy_geometry as vg


class ImportsWithoutIsaac(unittest.TestCase):
    def test_module_imports_without_the_simulator_modules(self):
        import subprocess
        import sys
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        code = "import sys; import vantage.dataset.render; print(sorted(m for m in ('pxr', 'omni', 'carb') if m in sys.modules))"
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [root, os.environ.get('PYTHONPATH', '')]))}
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=root, check=True).stdout.strip()
        self.assertEqual(out, '[]')                                  # a fresh interpreter: other tests may have imported the viewer modules


class Contrast(unittest.TestCase):
    def test_luminance_weights_and_ratio_rule(self):
        self.assertAlmostEqual(RD._lum([1, 1, 1]), 1., places=6)
        self.assertAlmostEqual(RD._lum([1, 0, 0]), .2126)
        # (max + .01) / (min + .01) >= 2: dark table (0.01) against a luminance of 0.03 is exactly 2
        table = (.01, .01, .01)
        self.assertTrue(RD.contrast_ok(table, (.03, .03, .03)))
        self.assertFalse(RD.contrast_ok(table, (.0299, .0299, .0299)))

    def test_hue_rule_needs_both_colours_saturated(self):
        a = colorsys.hsv_to_rgb(0.0, .8, .5); b = colorsys.hsv_to_rgb(40 / 360., .8, .5)     # same luminance class, 40 degrees apart
        c = colorsys.hsv_to_rgb(39 / 360., .8, .5)
        self.assertFalse(RD.contrast_ok(a, c))
        self.assertTrue(RD.contrast_ok(a, b))
        grey = (.4, .4, .4)
        self.assertFalse(RD.contrast_ok(grey, colorsys.hsv_to_rgb(.5, .8, .4)))               # grey table: the hue rule does not apply
        self.assertTrue(RD.contrast_ok(a, colorsys.hsv_to_rgb(.5, .8, .5)))                    # hue wraps: 180 degrees apart

    def test_solve_contrast_keeps_a_good_draw_and_repairs_a_bad_one(self):
        table = (.02, .02, .02)
        rgb, adjusted = RD.solve_contrast(table, .3, .5, .9)
        self.assertFalse(adjusted)
        self.assertEqual(rgb, RD._hsv_to_rgb(.3, .5, .9))
        grey_table = (.5, .5, .5)
        rgb, adjusted = RD.solve_contrast(grey_table, .3, .1, .5)                              # pale, desaturated, same luminance as the table
        self.assertTrue(adjusted); self.assertTrue(RD.contrast_ok(grey_table, rgb))
        h = colorsys.rgb_to_hsv(*rgb)
        self.assertAlmostEqual(h[0], .3, places=2); self.assertAlmostEqual(h[1], .1, places=2)  # the drawn hue and saturation are kept when the value alone suffices

    def test_solve_contrast_always_returns_a_colour_in_range(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            table = tuple(rng.uniform(0, 1, 3))
            rgb, _ = RD.solve_contrast(table, rng.uniform(), rng.uniform(.25, .8), rng.uniform(.3, 1.))
            self.assertTrue(all(0. <= x <= 1. for x in rgb))

    def test_hsv_to_rgb_clips_and_wraps(self):
        self.assertEqual(RD._hsv_to_rgb(1.25, 2., -1.), RD._hsv_to_rgb(.25, 1., 0.))


class Texture(unittest.TestCase):
    def render(self, kind, strength=.5, seed=1, base=(.3, .4, .5)):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 't.png')
            RD.texture_png(path, kind, base, strength, seed)
            return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

    def test_size_and_determinism(self):
        a, b = self.render('noise'), self.render('noise')
        self.assertEqual(a.shape, (256, 256, 3)); self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, self.render('noise', seed=2)))

    def test_checker_has_32_pixel_cells_and_two_levels(self):
        im = self.render('checker', strength=.5).astype(int)
        self.assertTrue(np.all(im[:32, :32] == im[0, 0])); self.assertFalse(np.all(im[0, 0] == im[0, 32]))
        self.assertTrue(np.all(im[:32, 32:64] == im[0, 32])); self.assertTrue(np.all(im[32:64, :32] == im[0, 32]))
        self.assertEqual(len({tuple(p) for p in im.reshape(-1, 3)}), 2)

    def test_strength_scales_the_modulation_and_zero_gives_a_flat_base(self):
        flat = self.render('checker', strength=0.); self.assertEqual(len({tuple(p) for p in flat.reshape(-1, 3)}), 1)
        self.assertTrue(np.allclose(flat[0, 0], np.array([.3, .4, .5]) * 255, atol=1))
        self.assertGreater(self.render('noise', strength=.8).std(), self.render('noise', strength=.2).std())

    @unittest.expectedFailure
    def test_noise_texture_tiles_seamlessly(self):
        # Documented as tileable, but the cubic resize mirrors at the image border instead of wrapping, so the left edge does not continue the right
        # edge (measured: the mean step across the seam is about 8 times the typical neighbour step). Left as is: changing it would change the
        # pixels of every noise-textured table of earlier renders.
        im = self.render('noise', strength=.8).astype(int)
        seam = np.abs(im[:, 0] - im[:, -1]).mean(); typical = np.abs(np.diff(im, axis=1)).mean()
        self.assertLess(seam, 4 * typical + 1)


class ExposureCard(unittest.TestCase):
    def image(self, value, size=256):
        return np.full((size, size, 3), value, np.uint8)

    def test_srgb_to_linear_known_points(self):
        self.assertAlmostEqual(float(RD.srgb_to_linear(0.)), 0.)
        self.assertAlmostEqual(float(RD.srgb_to_linear(1.)), 1.)
        self.assertAlmostEqual(float(RD.srgb_to_linear(.04)), .04 / 12.92)
        self.assertAlmostEqual(float(RD.srgb_to_linear(.5)), 0.21404114, places=6)

    def test_uniform_card_gives_its_linear_luminance(self):
        self.assertAlmostEqual(RD.card_p95(self.image(128), 128, 128, 20.), float(RD.srgb_to_linear(128 / 255.)), places=6)

    def test_only_the_disc_counts_and_the_95th_percentile_is_used(self):
        im = self.image(0)
        yy, xx = np.mgrid[0:256, 0:256]
        disc = (xx + .5 - 100) ** 2 + (yy + .5 - 100) ** 2 <= (0.8 * 20) ** 2
        im[disc] = 100
        self.assertAlmostEqual(RD.card_p95(im, 100, 100, 20.), float(RD.srgb_to_linear(100 / 255.)), places=6)
        n = int(disc.sum()); bright = np.argwhere(disc)[: int(.08 * n)]                              # 8% of the disc much brighter: above the 95th percentile
        for y, x in bright: im[y, x] = 250
        self.assertAlmostEqual(RD.card_p95(im, 100, 100, 20.), float(RD.srgb_to_linear(250 / 255.)), places=6)
        im2 = self.image(0); im2[disc] = 100
        for y, x in np.argwhere(disc)[: int(.03 * n)]: im2[y, x] = 250                              # 3%: below it
        self.assertAlmostEqual(RD.card_p95(im2, 100, 100, 20.), float(RD.srgb_to_linear(100 / 255.)), places=6)

    def test_a_card_that_is_too_small_or_out_of_frame_is_not_measured(self):
        self.assertIsNone(RD.card_p95(self.image(200), 128, 128, 3.))                                 # disc of radius 2.4 px: 18 pixels
        self.assertIsNone(RD.card_p95(self.image(200), -50, 128, 20.))
        self.assertIsNotNone(RD.card_p95(self.image(200), 128, 128, 4.))                              # radius 3.2 px: 32 pixels

    def test_rejection_threshold(self):
        m = C.EXPOSURE_MIN_CARD
        self.assertFalse(RD.exposure_needs_redraw(m)); self.assertFalse(RD.exposure_needs_redraw(m + 1e-9))
        self.assertTrue(RD.exposure_needs_redraw(m - 1e-9))
        self.assertFalse(RD.exposure_needs_redraw(float('inf')))                                       # no camera saw the card: nothing to correct
        self.assertTrue(RD.exposure_needs_redraw(float('nan')))
        self.assertEqual(C.EXPOSURE_MIN_CARD, .30)


class FakeHub(RD.Hub):
    """The exposure loop of Hub.enforce_exposure with a scripted probe and a recording light setter (no stage)."""
    def __init__(self, script):
        self.script = script; self.probes = 0; self.lights = []

    def exposure_probe(self, clones):
        out = {c.idx: self.script(c, self.probes) for c in clones}
        self.probes += 1
        return out

    def set_key_light(self, c, light):
        self.lights.append((c.idx, dict(light)))


def clone(idx, task='peg', seed=2000):
    light = dict(key_azimuth_deg=10., key_elevation_deg=50., key_intensity_scale=1., key_cct_K=5000., key_rgb=RZ.cct_to_rgb(5000.))
    return SimpleNamespace(idx=idx, task=task, rdraw={'seed': seed, 'draw_id': 0, 'light': light})


class ExposureRejectionLoop(unittest.TestCase):
    def test_a_bright_enough_wave_is_measured_once_and_never_redrawn(self):
        hub = FakeHub(lambda c, n: .5); cl = [clone(0), clone(1, 'bipeg')]
        rec = hub.enforce_exposure(cl, log=lambda *a: None)
        self.assertEqual(hub.probes, 1); self.assertEqual(hub.lights, [])
        self.assertTrue(all(r['passed'] and r['redraws'] == 0 for r in rec.values()))
        self.assertEqual(cl[0].rdraw['light']['exposure']['final_p95'], .5)

    def test_a_dark_clone_gets_new_lights_until_it_passes_and_only_that_clone(self):
        hub = FakeHub(lambda c, n: (.1 if n < 3 else .4) if c.idx == 1 else .5)
        cl = [clone(0), clone(1, 'bipeg')]; original = dict(cl[1].rdraw['light'])
        rec = hub.enforce_exposure(cl, log=lambda *a: None)
        self.assertEqual(hub.probes, 4); self.assertEqual(rec[1]['redraws'], 3); self.assertTrue(rec[1]['passed'])
        self.assertEqual({i for i, _ in hub.lights}, {1})
        self.assertEqual(cl[1].rdraw['light_original'] if 'light_original' in cl[1].rdraw else None, original)
        self.assertEqual(rec[1]['measured'], [.1, .1, .1, .4])
        self.assertNotIn('light_original', cl[0].rdraw)
        lo, hi = C.KEY_EL; self.assertTrue(all(lo <= l['key_elevation_deg'] <= hi for _, l in hub.lights))
        self.assertTrue(all(C.KEY_CCT[0] <= l['key_cct_K'] <= C.KEY_CCT[1] for _, l in hub.lights))

    def test_the_rejection_loop_is_bounded(self):
        hub = FakeHub(lambda c, n: .01); cl = [clone(0)]
        rec = hub.enforce_exposure(cl, log=lambda *a: None)
        self.assertEqual(hub.probes, C.EXPOSURE_MAX_TRIES + 1)
        self.assertEqual(rec[0]['redraws'], C.EXPOSURE_MAX_TRIES); self.assertFalse(rec[0]['passed'])
        self.assertEqual(rec[0]['final_p95'], .01)

    def test_the_redraws_are_deterministic_given_the_seed(self):
        def run():
            hub = FakeHub(lambda c, n: .1 if n < 2 else .5); cl = [clone(0, seed=2003)]
            hub.enforce_exposure(cl, log=lambda *a: None)
            return [l for _, l in hub.lights]
        a, b = run(), run()
        self.assertEqual(a, b); self.assertNotEqual(a[0], a[1])

    def test_the_original_light_is_kept_and_a_wave_without_a_card_passes(self):
        hub = FakeHub(lambda c, n: float('inf')); cl = [clone(0)]
        rec = hub.enforce_exposure(cl, log=lambda *a: None)
        self.assertTrue(rec[0]['passed']); self.assertEqual(hub.lights, [])


class SegmentationIds(unittest.TestCase):
    def test_instance_ids_map_to_the_view_source_ids_by_longest_registered_prefix(self):
        c = SimpleNamespace(view=SimpleNamespace(camera=SimpleNamespace(objects={'/W/tool': 1, '/W/table': 2, '/W/obj': 5, '/W/obj/sub': 7})))
        seg = {'data': np.array([[1, 2], [3, 4]]), 'info': {'idToLabels': {'1': '/W/tool/link', '2': '/W/table', '3': '/W/obj/sub/mesh', '4': '/W/other'}}}
        out = RD.seg_to_source_ids(c, seg)
        self.assertEqual(out.tolist(), [[1, 2], [7, -1]]); self.assertEqual(out.dtype, np.int16)
        seg['info']['idToLabels']['4'] = '/W/obj_two'                                                 # a prefix must end at a path boundary only if it is a whole name
        self.assertEqual(int(RD.seg_to_source_ids(c, seg)[1, 1]), -1)


class MarkerGeometry(unittest.TestCase):
    def test_marker_sits_ahead_of_the_tip_along_the_jaw_axis(self):
        from scipy.spatial.transform import Rotation
        q = Rotation.from_euler('y', 90, degrees=True).as_quat()
        tool = np.zeros((2, 1, 7)); tool[..., 3:] = q; tool[..., :3] = [[[10., 20., 30.]], [[0, 0, 0]]]
        p = vg.marker_points(tool, RD.MARKER_FWD)
        shift = RD.MARKER_FWD / 5. * 1000.                                                              # 3.2 mm real
        self.assertAlmostEqual(shift, 3.2)
        self.assertTrue(np.allclose(p[0, 0], [10. + shift, 20., 30.], atol=1e-9))                       # tip z axis turned onto +x
        self.assertTrue(np.allclose(vg.marker_points(tool, 0.), tool[..., :3]))

    def test_projected_marker_radius_matches_the_expected_sphere_area(self):
        cams, _ = CM.sample_cameras(np.array([2.7, 0., 3.5]) + np.random.default_rng(0).uniform(-.1, .1, (30, 3)), 0., seed=1, k=2, n_heldout=1)
        K = CM.labels_for(cams[0])[0]; T = CM.labels_for(cams[0])[1]
        eye = T[:3, 3]; target = eye + T[:3, 2] * 600.
        uv, z = vg.project(K, T, target)
        self.assertTrue(np.allclose(uv, [128., 128.], atol=1e-6)); self.assertAlmostEqual(float(z), 600., places=6)
        rad = K[0, 0] * (vg.R_MARK / vg.SCALE * 1000.) / z
        self.assertAlmostEqual(rad, K[0, 0] * 2.4 / 600., places=9)


class CameraFitting(unittest.TestCase):
    def test_fit_distance_frames_the_points_exactly_at_the_margin(self):
        rng = np.random.default_rng(3)
        pts = np.array([2.7, 0., 3.5]) + rng.uniform(-.1, .1, (25, 3)); tan_v = np.tan(np.radians(45) / 2); margin = .12
        direction = np.array([.5, .3, .8]); direction /= np.linalg.norm(direction)
        eye, target = CM.fit_distance(pts, direction, tan_v, margin)
        R = CM.look_at_cv(eye, target)
        uv, z = CM.project_cv(pts, eye, R, C.IMG / 2 / tan_v)
        ndc = (uv - C.IMG / 2) / (C.IMG / 2)
        self.assertTrue((z > 0).all())
        self.assertAlmostEqual(float(np.abs(ndc).max()), 1 - margin, delta=2e-3)                       # the extent just fits
        self.assertTrue(np.allclose((eye - target) / np.linalg.norm(eye - target), direction))        # the view direction is kept
        eye2, target2 = CM.fit_distance(pts, direction, tan_v, margin + .1)
        self.assertGreater(np.linalg.norm(eye2 - target2), np.linalg.norm(eye - target))                # a larger margin backs the camera off


if __name__ == '__main__':
    unittest.main()

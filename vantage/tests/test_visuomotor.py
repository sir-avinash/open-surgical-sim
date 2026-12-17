"""Vision-only controller: input contract, process isolation, stereo geometry and perception on synthetic frames.

Replay: a short synthetic observation stream is built on the fly (no simulator); VM_STREAM=<dir holding stream.pkl> replays a real recording as well."""
import ast
import os
import pickle
import subprocess
import sys
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vantage.scripts.vm_client import ControllerProcess
from vantage.visuomotor import controller as ctl, perception as V, priors as P, rig, tracking

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = os.path.join(ROOT, 'vantage', 'visuomotor')
WORKER = os.path.join(ROOT, 'vantage', 'scripts')
ALLOWED = {'numpy', 'scipy', 'cv2', 'time'}


class ImportContract(unittest.TestCase):
    def test_package_imports_only_numpy_scipy_opencv(self):
        for name in sorted(os.listdir(PACKAGE)):
            if not name.endswith('.py'):
                continue
            with open(os.path.join(PACKAGE, name)) as handle:
                tree = ast.parse(handle.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertLessEqual({a.name.split('.')[0] for a in node.names}, ALLOWED, name)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertIn(node.module.split('.')[0], ALLOWED, name)
                elif isinstance(node, ast.Call) and getattr(node.func, 'id', None) in ('open', 'eval', 'exec', '__import__'):
                    self.fail(f'{name} calls {node.func.id}')

    def test_importing_the_package_loads_no_simulator_module(self):
        code = ("import sys; from vantage.visuomotor import controller; "
                "print(sorted(m for m in ('surgical_sim', 'newton', 'warp', 'torch', 'mujoco', 'pxr', 'omni') if m in sys.modules))")
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
        self.assertEqual(out, '[]')


class Sandbox(unittest.TestCase):
    def refused(self, attempt):
        code = ("import sys\nsys.path.insert(0, %r)\nsys.path.append(%r)\nimport vm_controller_worker as w\nw.guard([])\n"
                "try:\n    %s\nexcept PermissionError:\n    sys.exit(7)\nsys.exit(0)\n") % (WORKER, ROOT, attempt)
        return subprocess.run([sys.executable, '-I', '-c', code], cwd='/').returncode == 7

    def test_simulator_imports_are_refused(self):
        for attempt in ('import surgical_sim', 'import vantage', 'import warp'):
            self.assertTrue(self.refused(attempt), attempt)

    def test_reading_task_sources_and_spawning_processes_is_refused(self):
        self.assertTrue(self.refused('open(%r).read()' % os.path.join(ROOT, 'surgical_sim', 'envs', 'needle_rings.py')))
        self.assertTrue(self.refused("import subprocess; subprocess.Popen(['true'])"))

    def test_writing_files_is_refused(self):
        self.assertTrue(self.refused("open('/tmp/vantage_sandbox_probe', 'w')"))


class BlindController(unittest.TestCase):
    def test_blind_controller_stops_without_acting(self):
        cams = rig.stereo_rig()
        proc = ControllerProcess(cams)
        black = [np.zeros((rig.HEIGHT, rig.WIDTH, 3), np.uint8)] * 2
        eef = [np.array([2.5, .2, 3.7, 0, 0, 0, 1.]), np.array([2.5, -.2, 3.7, 0, 0, 0, 1.])]
        for _ in range(6):
            cmd = proc.step(eef, [0., 0.], black)
        end = proc.finish()
        self.assertEqual(cmd['status'], 'failed')
        self.assertIn('ring', cmd['reason'])
        self.assertTrue(np.allclose(cmd['pose'][0][0], eef[0][:3]))      # holds position when it cannot see
        self.assertEqual((end['violations'], end['forbidden_loaded']), ([], []))


STREAM = os.environ.get('VM_STREAM', '')


def load(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def replay(rec, root):
    """Feed a recorded observation stream (the format `vm_run --record` writes) to a fresh controller process; return the first mismatch or None."""
    proc = ControllerProcess([rig.Camera(*c) for c in rec['cameras']], inject_pick_offset=rec['inject_pick_offset'])
    problem = None
    for i, step in enumerate(rec['steps']):
        images = None
        if step['images']:
            z = np.load(os.path.join(root, step['images']))
            images = [z['L'], z['R']]
        cmd = proc.step(step['eef'], step['jaw'], images)
        if (cmd['stage'], cmd['want_images']) != (step['stage'], step['want_images']) or not np.allclose(cmd['action'], step['action']):
            problem = i
            break
    end = proc.finish()
    return problem, end


def synthetic_stream(root, steps=8, seed=0):
    """Record a short observation stream without a simulator: fixed-seed jittered tool poses and a synthetic stereo scene (a red ball on black,
    drawn through the rig's cameras). The controller's own replies decide which steps carry images, as in `vm_run`. Written in the
    `vm_run --record` layout (root/seed0/stream.pkl, root/seed0/NNNN.npz); returns the seed directory."""
    rng = np.random.default_rng(seed)
    cams = rig.stereo_rig()
    images = ball_images(cams, np.array([2.7, .05, 3.55]))
    os.makedirs(os.path.join(root, 'seed0'))
    proc = ControllerProcess(cams)
    stream, want = [], True
    for step in range(1, steps + 1):
        eef = [np.r_[2.5 + .01 * rng.standard_normal(), .2, 3.7, 0, 0, 0, 1.], np.r_[2.5, -.2 + .01 * rng.standard_normal(), 3.7, 0, 0, 0, 1.]]
        jaw = [0., 0.]
        name = None
        if want:
            name = f'seed0/{step:04d}.npz'
            np.savez_compressed(os.path.join(root, name), L=images[0], R=images[1])
        cmd = proc.step(eef, jaw, images if want else None)
        stream.append({'eef': eef, 'jaw': jaw, 'images': name, 'action': cmd['action'], 'pose': cmd['pose'], 'stage': cmd['stage'],
                       'want_images': cmd['want_images']})
        want = cmd['want_images']
        if cmd['status'] != 'running':
            break
    proc.finish()
    with open(os.path.join(root, 'seed0', 'stream.pkl'), 'wb') as fh:
        pickle.dump({'cameras': [(c.eye, c.R, c.f, c.width, c.height) for c in cams], 'inject_pick_offset': 0., 'steps': stream}, fh)
    return os.path.join(root, 'seed0')


class Replay(unittest.TestCase):
    """Commands are a function of the observation stream alone: replaying a recorded stream through a fresh controller process reproduces them.
    Always runs on a short synthetic stream built here; VM_STREAM=<dir with stream.pkl> adds a replay of a real recording (from `vm_run --record`)."""

    def test_synthetic_stream_replays_identically(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            seed_dir = synthetic_stream(root)
            rec = load(os.path.join(seed_dir, 'stream.pkl'))
            self.assertGreaterEqual(len(rec['steps']), 2)
            self.assertTrue(rec['steps'][0]['images'] and rec['steps'][0]['want_images'] is not None)
            problem, end = replay(rec, root)
            self.assertIsNone(problem)
            self.assertEqual((end['violations'], end['forbidden_loaded']), ([], []))

    def test_a_perturbed_stream_is_detected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            rec = load(os.path.join(synthetic_stream(root), 'stream.pkl'))
            rec['steps'][0]['action'] = np.asarray(rec['steps'][0]['action']) + .5          # a recording that does not match the controller
            problem, _ = replay(rec, root)
            self.assertEqual(problem, 0)

    @unittest.skipUnless(os.path.exists(os.path.join(STREAM, 'stream.pkl')), 'set VM_STREAM to a recorded observation stream')
    def test_recorded_stream_replays_identically(self):
        rec = load(os.path.join(STREAM, 'stream.pkl'))
        problem, end = replay(rec, os.path.dirname(STREAM))
        self.assertIsNone(problem)
        self.assertEqual((end['violations'], end['forbidden_loaded']), ([], []))


class StereoRig(unittest.TestCase):
    def test_rig_geometry(self):
        a, b = rig.stereo_rig()
        self.assertAlmostEqual(float(np.linalg.norm(a.eye - b.eye)), rig.BASELINE)
        self.assertTrue(np.allclose(a.R, b.R))
        self.assertAlmostEqual(float(np.linalg.det(a.R)), 1.)
        centre = rig.LOOK_AT
        mid = (a.project(centre) + b.project(centre)) / 2.      # parallel stereo: the look-at point is at the centre of the pair
        self.assertLess(np.linalg.norm(mid - [a.cx, a.cy]), 1.5)
        self.assertAlmostEqual(float(a.project(centre)[0] - b.project(centre)[0]), a.f * rig.BASELINE / rig.DISTANCE, delta=1.)   # disparity
        self.assertAlmostEqual(float(np.degrees(np.arcsin(((a.eye + b.eye) / 2 - centre)[2] / rig.DISTANCE))), rig.ELEVATION_DEG, places=6)

    def test_project_ray_triangulate_round_trip(self):
        cams = rig.stereo_rig()
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = rig.LOOK_AT + rng.uniform(-.15, .15, 3)
            uvs = [c.project(p) for c in cams]
            self.assertTrue(np.allclose(rig.triangulate(cams, uvs), p, atol=1e-9))
            for c, uv in zip(cams, uvs):
                d = c.ray(uv)
                self.assertAlmostEqual(float(np.linalg.norm(d)), 1.)
                self.assertTrue(np.allclose(c.eye + d * np.linalg.norm(p - c.eye), p, atol=1e-9))

    def test_triangulation_error_under_pixel_noise_is_millimetric(self):
        cams = rig.stereo_rig(); rng = np.random.default_rng(1)
        p = rig.LOOK_AT
        errs = [np.linalg.norm(rig.triangulate(cams, [c.project(p) + rng.normal(0, .5, 2) for c in cams]) - p) for _ in range(50)]
        self.assertLess(np.median(errs) * 200., 2.)       # scene units are 200 mm: median error under 2 mm at 0.5 px noise


class Priors(unittest.TestCase):
    def test_arc_is_a_half_circle_with_unit_tangents(self):
        pts = P.arc_local(np.linspace(-90, 90, 19))
        self.assertTrue(np.allclose(np.linalg.norm(pts, axis=1), P.NEEDLE_R))
        self.assertTrue(np.allclose(P.arc_local(-90.), [0, -P.NEEDLE_R, 0]) and np.allclose(P.arc_local(90.), [0, P.NEEDLE_R, 0]))
        t = P.arc_tangent_local(np.linspace(-90, 90, 19))
        self.assertTrue(np.allclose(np.linalg.norm(t, axis=1), 1.))
        h = 1e-4
        fd = (P.arc_local(20. + h) - P.arc_local(20. - h)) / (np.radians(2 * h) * P.NEEDLE_R)
        self.assertTrue(np.allclose(fd, P.arc_tangent_local(20.), atol=1e-6))


def ball_images(cams, ball, radius_px=20, colour=(255, 0, 0)):
    out = []
    for cam in cams:
        im = np.zeros((cam.height, cam.width, 3), np.uint8)
        u, v = cam.project(ball)
        cv2.circle(im, (int(round(u)), int(round(v))), radius_px, colour, -1)
        out.append(im)
    return out


def needle_masks_for(cams, c, R):
    out = []
    a = np.linspace(-90, 90, 400)
    for cam in cams:
        m = np.zeros((cam.height, cam.width), np.uint8)
        uv = cam.project(V.arc_world(c, R, a))
        width = int(np.ceil(2 * P.NEEDLE_VISUAL_R * cam.f / np.linalg.norm(c - cam.eye)))
        cv2.polylines(m, [np.round(uv).astype(np.int32)], False, 1, thickness=width)
        out.append((m, np.zeros_like(m), None))
    return out


class PerceptionOnSyntheticFrames(unittest.TestCase):
    def test_red_ball_is_triangulated(self):
        cams = rig.stereo_rig(); ball = np.array([2.7, .05, 3.55])
        got = V.detect_ball(ball_images(cams, ball), cams)
        self.assertLess(np.linalg.norm(got - ball) * 200., 2.)

    def test_no_ball_in_a_blue_frame(self):
        cams = rig.stereo_rig()
        self.assertIsNone(V.detect_ball(ball_images(cams, np.array([2.7, 0, 3.55]), colour=(0, 0, 255)), cams))

    def test_colour_rules(self):
        im = np.zeros((4, 4, 3), np.uint8); im[0] = (255, 0, 0); im[1] = (0, 120, 255); im[2] = (255, 220, 0); im[3] = (200, 200, 200)
        for rule, row in ((V.RED, 0), (V.BLUE, 1), (V.YELLOW, 2)):
            m = V.colour_mask(im, rule)
            self.assertTrue(m[row].all() and m.sum() == 4, (rule, m))

    def test_needle_fit_recovers_a_perturbed_pose(self):
        cams = rig.stereo_rig()
        c = np.array([2.75, 0., 3.6]); R = Rotation.from_euler('xyz', [.3, -.5, .8])
        masks = needle_masks_for(cams, c, R)
        c0 = c + [.004, -.003, .002]; R0 = Rotation.from_rotvec([.05, -.04, .06]) * R
        fit = V.fit_needle(masks, cams, c0, R0)
        self.assertLess(np.linalg.norm(fit['c'] - c), np.linalg.norm(c0 - c))
        self.assertLess(np.linalg.norm(fit['c'] - c) * 200., 1.0)           # under 1 mm real on a clean mask
        self.assertLess(np.degrees((fit['R'] * R.inv()).magnitude()), 3.)
        self.assertGreater(fit['coverage'], .9)

    def test_presence_separates_the_true_pose_from_a_displaced_one(self):
        cams = rig.stereo_rig()
        c = np.array([2.75, 0., 3.6]); R = Rotation.from_euler('xyz', [.3, -.5, .8])
        views = V.make_views(needle_masks_for(cams, c, R), cams)
        true, _ = V.presence(views, c, R); off, _ = V.presence(views, c + [.02, 0, 0], R)
        self.assertGreater(true, .95); self.assertLess(off, .5)


class HeldNeedleAndGeometry(unittest.TestCase):
    def test_relative_and_compose_are_inverse(self):
        eef = np.r_[1., 2., 3., Rotation.from_euler('xyz', [.1, .2, .3]).as_quat()]
        c = np.array([1.1, 2.2, 3.3]); R = Rotation.from_euler('z', .4)
        rel = tracking.relative(eef, c, R)
        c2, R2 = tracking.compose(eef, rel)
        self.assertTrue(np.allclose(c2, c)); self.assertAlmostEqual((R2 * R.inv()).magnitude(), 0., places=9)

    def test_passage_requires_wire_on_both_sides_inside_the_opening(self):
        ring_c, ring_a = np.array([2.7, 0., 3.5]), np.array([1., 0., 0.])
        # needle plane contains the ring axis, centre on the axis: the arc crosses the ring plane at the hole centre
        R = Rotation.from_matrix(np.array([[0, 0, 1.], [0, 1., 0], [-1., 0, 0]]) @ np.eye(3))
        ok, rho = ctl.passage(ring_c, ring_a, ring_c + [0, 0, 0], R)
        self.assertIsInstance(ok, bool)
        far_ok, _ = ctl.passage(ring_c, ring_a, ring_c + [0, 0, .5], R)
        self.assertFalse(far_ok)

    def test_interp_ends_at_target_with_bounded_steps(self):
        out = ctl._interp([0, 0, 0], Rotation.identity(), [.1, 0, 0], Rotation.from_euler('z', 1.), dp=.02)
        self.assertTrue(np.allclose(out[-1][0], [.1, 0, 0]))
        self.assertLessEqual(max(np.linalg.norm(b[0] - a[0]) for a, b in zip(out[:-1], out[1:])), .02 + 1e-9)

    def test_grasp_pose_frame_is_orthonormal_and_on_the_wire(self):
        c, R = np.array([2.7, 0., 3.5]), Rotation.from_euler('xyz', [.2, .1, .3])
        g, d, frame = ctl._grasp_pose(c, R, 33., ctl.D_LEFT)
        self.assertAlmostEqual(float(np.linalg.norm(g - c)), P.NEEDLE_R)
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.)
        M = frame.as_matrix()
        self.assertTrue(np.allclose(M.T @ M, np.eye(3), atol=1e-9))
        self.assertTrue(np.allclose(M[:, 1], d, atol=1e-9))      # yaw-link +y is the jaw axis


class Interface(unittest.TestCase):
    def test_controller_starts_in_the_documented_state(self):
        c = ctl.Controller(rig.stereo_rig())
        self.assertEqual((c.status, c.stage, c.want), ('running', 'start', True))
        self.assertEqual(c.retries, {'pick': 0, 'left_close': 0, 'right_close': 0})

    def test_step_returns_the_documented_command_keys(self):
        c = ctl.Controller(rig.stereo_rig())
        eef = [np.array([2.5, .2, 3.7, 0, 0, 0, 1.]), np.array([2.5, -.2, 3.7, 0, 0, 0, 1.])]
        cmd = c.step({'eef': eef, 'jaw': [0., 0.], 'images': None})
        for key in ('action', 'pose', 'stage', 'status', 'reason', 'want_images', 'overlay', 'retries'):
            self.assertIn(key, cmd)
        self.assertEqual(len(cmd['action']), 10)


if __name__ == '__main__':
    unittest.main()

"""Camera framing, surface sampling, contrast measurement and skin subdivision: pure numpy, no simulator."""
import unittest
from types import SimpleNamespace

import numpy as np

from vantage.rendering import presentation as look
from vantage.rendering import smooth_skin as skin


CUBE = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)]) - .5


def tetra_cube():
    """Five positively oriented tetrahedra filling a cube: a closed mesh with 12 boundary triangles."""
    tets = np.array([[0, 1, 2, 4], [1, 2, 3, 7], [1, 4, 5, 7], [2, 4, 6, 7], [1, 2, 4, 7]])
    p = CUBE[tets]
    vol = np.einsum('ij,ij->i', np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    return tets


class SurfaceSampling(unittest.TestCase):
    def test_same_seed_same_record_and_json_safe(self):
        import json
        a, b = look.sample_surface('teal', 3), look.sample_surface('teal', 3)
        self.assertEqual(a, b)
        json.dumps(a)

    def test_seeds_differ_and_black_keeps_hue(self):
        self.assertNotEqual(look.sample_surface('gray', 1)['color'], look.sample_surface('gray', 2)['color'])
        self.assertEqual(look.sample_surface('black', 4)['hue_shift'], 0.)

    def test_ranges(self):
        for seed in range(25):
            r = look.sample_surface('navy', seed)
            self.assertTrue(.85 <= r['brightness_gain'] <= 1.15 and .85 <= r['roughness'] <= 1.)
            self.assertTrue(all(0. <= c <= 1. for c in r['color']))

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            look.sample_surface('purple')


class CameraFraming(unittest.TestCase):
    K = SimpleNamespace(tan_v=np.tan(np.radians(45) / 2), aspect=16 / 9)

    def test_look_at_is_a_rotation_looking_at_the_target(self):
        eye, target = np.array([1., 2., 3.]), np.array([0., 0., 0.])
        rot = look.look_at_world(eye, target)
        self.assertTrue(np.allclose(rot.T @ rot, np.eye(3), atol=1e-12))
        self.assertAlmostEqual(np.linalg.det(rot), 1., places=12)
        forward = -rot[:, 2]
        self.assertTrue(np.allclose(forward, (target - eye) / np.linalg.norm(target - eye)))
        ndc, depth = look.project(target[None], eye, rot, self.K)
        self.assertTrue(np.allclose(ndc, 0., atol=1e-12))
        self.assertAlmostEqual(float(depth[0]), float(np.linalg.norm(target - eye)), places=12)

    def test_projection_handedness(self):
        eye, target = np.array([0., -2., 0.5]), np.array([0., 0., 0.5])
        rot = look.look_at_world(eye, target)
        right, _ = look.project(np.array([[.3, 0., .5]]), eye, rot, self.K)
        up, _ = look.project(np.array([[0., 0., .8]]), eye, rot, self.K)
        self.assertGreater(right[0, 0], 0.)
        self.assertGreater(up[0, 1], 0.)

    def test_fit_camera_keeps_every_point_inside_the_margin(self):
        rng = np.random.default_rng(0)
        pts = rng.uniform([-.3, -.2, 0.], [.3, .2, .15], (60, 3))
        for margin in (.1, .18, .3):
            eye, target = look.fit_camera(pts, [1., -1., 1.], self.K, margin=margin)
            ndc, depth = look.project(pts, eye, look.look_at_world(eye, target), self.K)
            self.assertTrue((depth > 0).all())
            self.assertLessEqual(np.abs(ndc).max(), 1. - margin + 1e-3)
            self.assertGreater(np.abs(ndc).max(), 1. - margin - .05)    # tight fit, not just far away

    def test_fit_camera_preserves_view_direction(self):
        pts = np.random.default_rng(1).uniform(-.2, .2, (30, 3))
        d = np.array([.5, -.5, .7071])
        eye, target = look.fit_camera(pts, d, self.K)
        got = (eye - target) / np.linalg.norm(eye - target)
        self.assertTrue(np.allclose(got, d / np.linalg.norm(d), atol=1e-9))


class ContrastMeasurement(unittest.TestCase):
    def frame(self, obj_rgb):
        img = np.zeros((40, 40, 3), np.uint8)
        mask = np.zeros((40, 40), int)
        img[:] = (20, 20, 25)
        img[10:30, 10:30] = obj_rgb
        mask[10:30, 10:30] = 5
        mask[:, :5] = 2
        return img, mask

    def test_bright_object_on_dark_table(self):
        img, mask = self.frame((230, 60, 60))
        out = look.surface_contrast(img, mask)
        self.assertEqual(list(out), [5])
        self.assertGreater(out[5]['luminance_ratio'], 2.)
        self.assertEqual(out[5]['pixels'], 400)

    def test_identical_colour_has_ratio_one(self):
        img, mask = self.frame((20, 20, 25))
        self.assertAlmostEqual(look.surface_contrast(img, mask)[5]['luminance_ratio'], 1., places=6)

    def test_no_table_pixels_gives_empty_result(self):
        img, mask = self.frame((230, 60, 60))
        self.assertEqual(look.surface_contrast(img, np.full_like(mask, 5)), {})

    def test_hue_difference_wraps(self):
        img = np.zeros((40, 40, 3), np.uint8); mask = np.zeros((40, 40), int)
        img[:] = (200, 10, 10); mask[:, :20] = 0         # table: red
        img[:, 20:] = (200, 10, 40); mask[:, 20:] = 7    # object: red with a little blue
        mask[:, :20] = 2
        self.assertLess(look.surface_contrast(img, mask)[7]['hue_diff_deg'], 30.)

    def test_mask_width_fraction(self):
        m = np.zeros((10, 20), int); m[:, 5:9] = 4
        self.assertAlmostEqual(look.mask_width_fraction(m, 4), 4 / 20)
        self.assertEqual(look.mask_width_fraction(m, 9), 0.)


class Meshes(unittest.TestCase):
    def test_boundary_faces_of_a_tet_cube(self):
        faces = look.boundary_faces(tetra_cube())
        self.assertEqual(len(faces), 12)
        key = {tuple(sorted(f)) for f in faces.tolist()}
        self.assertEqual(len(key), 12)

    def test_boundary_of_a_single_tet_is_all_four_faces(self):
        self.assertEqual(len(look.boundary_faces([[0, 1, 2, 3]])), 4)

    def test_loop_subdivision_counts_and_weights(self):
        faces = look.boundary_faces(tetra_cube())
        nv = int(faces.max()) + 1
        f1, M1 = skin.loop_subdivide(faces, nv, levels=1)
        self.assertEqual(len(f1), 4 * len(faces))
        # closed mesh: Euler characteristic of a sphere survives subdivision
        verts = M1.shape[0]
        edges = len(f1) * 3 // 2
        self.assertEqual(verts - edges + len(f1), 2)
        self.assertTrue(np.allclose(np.asarray(M1.sum(1)).ravel(), 1.))     # affine combination of the particles
        f2, M2 = skin.loop_subdivide(faces, nv, levels=2)
        self.assertEqual(len(f2), 16 * len(faces))
        self.assertEqual(M2.shape[1], nv)

    def test_subdivision_smooths_shading_normals(self):
        pts = CUBE
        faces = look.boundary_faces(tetra_cube())
        coarse_face, coarse_vertex = skin.neighbour_normal_angles(pts, faces)
        self.assertGreater(coarse_face.max(), 80.)                        # a cube has right-angle edges
        f2, M = skin.loop_subdivide(faces, len(pts), levels=2)
        fine_face, _ = skin.neighbour_normal_angles(M @ pts, f2)
        self.assertLess(fine_face.max(), coarse_face.max())

    def test_vertex_normals_are_unit_and_outward_on_a_sphere(self):
        faces = look.boundary_faces(tetra_cube())
        pts = CUBE
        f2, M = skin.loop_subdivide(faces, len(pts), levels=1)
        p = M @ pts
        n = skin.vertex_normals(p, f2)
        self.assertTrue(np.allclose(np.linalg.norm(n, axis=1), 1.))
        self.assertTrue((np.einsum('ij,ij->i', n, p) > 0).all() or (np.einsum('ij,ij->i', n, p) < 0).all())


class PackageContract(unittest.TestCase):
    def test_import_is_light(self):
        import subprocess, sys
        code = ("import sys, vantage; print(vantage.__version__); "
                "print(sorted(m for m in ('torch', 'newton', 'warp', 'pxr', 'omni', 'surgical_sim') if m in sys.modules))")
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.split('\n')
        self.assertEqual(out[0], '0.1.0')
        self.assertEqual(out[1], '[]')

    def test_command_table_only_lists_importable_modules(self):
        import importlib.util
        from vantage import __main__ as entry
        for module, _ in entry.available().values():
            self.assertIsNotNone(importlib.util.find_spec(module))


if __name__ == '__main__':
    unittest.main()

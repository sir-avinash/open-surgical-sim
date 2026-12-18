"""GrapePeel helpers that need no GPU: tetrahedral grape mesh, jaw-box projection, the stretch-ratio weld break and the box signed distance."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from vantage.rendering.presentation import boundary_faces
from vantage.tasks import grape_peel as gp
from vantage.validation import penetration_meter as pm


class GrapeMesh(unittest.TestCase):
    def setUp(self):
        self.n, self.a, self.c = 4, .07, .09
        self.X, self.T = gp.ellipsoid_tets(self.n, self.a, self.c)

    def test_vertex_count_and_semi_axes(self):
        self.assertEqual(len(self.X), (self.n + 1) ** 3)
        self.assertAlmostEqual(self.X[:, 0].max(), self.a); self.assertAlmostEqual(self.X[:, 2].max(), self.c)
        r = np.linalg.norm(self.X / [self.a, self.a, self.c], axis=1)
        self.assertLessEqual(r.max(), 1. + 1e-9)

    def test_all_tets_have_positive_volume_and_fill_the_spheroid(self):
        p = self.X[self.T]
        vol = np.einsum('ij,ij->i', np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6.
        self.assertTrue((vol > 0).all())
        full = 4 / 3 * np.pi * self.a * self.a * self.c
        self.assertGreater(vol.sum(), .6 * full)      # a coarse cube-to-ball map under-fills the sphere but never over-fills
        self.assertLess(vol.sum(), full * 1.05)

    def test_boundary_is_a_closed_surface(self):
        faces = boundary_faces(self.T)
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((counts == 2).all())
        euler = len(np.unique(faces)) - len(counts) + len(faces)
        self.assertEqual(euler, 2)


class ProjectOutOfBoxes(unittest.TestCase):
    BOX = (np.zeros(3), np.eye(3), np.array([.01, .01, .01]))

    def test_points_inside_move_to_the_clearance_surface_along_the_nearest_axis(self):
        X = np.array([[.009, 0., 0.], [0., 0., -.002], [.5, 0., 0.]])
        n = gp.project_out_of_boxes(X, [self.BOX], .001)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(X[0, 0], .011); self.assertAlmostEqual(X[1, 2], -.011)
        self.assertTrue(np.allclose(X[2], [.5, 0, 0]))        # far point untouched

    def test_outside_point_within_r_is_pushed_out_to_r(self):
        X = np.array([[.0105, 0., 0.]])
        gp.project_out_of_boxes(X, [self.BOX], .001)
        self.assertAlmostEqual(X[0, 0], .011)

    def test_skip_mask_and_rotation(self):
        X = np.array([[.0, .0, .0], [.0, .0, .0]])
        n = gp.project_out_of_boxes(X, [self.BOX], .001, skip=np.array([True, False]))
        self.assertEqual(n, 1)
        self.assertTrue(np.allclose(X[0], 0.))
        R = Rotation.from_euler('z', np.pi / 2).as_matrix()
        Y = np.array([[0., .0095, 0.]])
        gp.project_out_of_boxes(Y, [(np.zeros(3), R, np.array([.02, .01, .01]))], .001)
        self.assertAlmostEqual(abs(Y[0, 0]), .011, places=9)      # pushed along the nearest local face axis (local y = world x)
        self.assertAlmostEqual(Y[0, 1], .0095, places=9)

    def test_result_is_outside_every_box(self):
        rng = np.random.default_rng(0)
        X = rng.uniform(-.02, .02, (200, 3))
        gp.project_out_of_boxes(X, [self.BOX], .001)
        d = pm.sd_box(X, np.r_[np.zeros(3), 0, 0, 0, 1.], self.BOX[2])
        self.assertGreaterEqual(d.min(), .001 - 1e-9)


def weld_stub():
    """Four flap particles in a row: 0 and 1 welded, 2 and 3 free; edges 0-1, 1-2, 2-3 at rest length 1."""
    pos = np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]])
    anchors = pos.copy()
    return SimpleNamespace(
        flap_ids=np.arange(4), flap_edges=np.array([[0, 1], [1, 2], [2, 3]]), flap_edge_rest=np.ones(3),
        weld_on=np.array([True, True, False, False]), seam_on=np.zeros(4, bool), stat=dict(max_stretch=0., breaks=0),
        STRETCH_BREAK=gp.GrapePeel.STRETCH_BREAK, _pinned_mask=lambda: np.zeros(4, bool), _anchors=lambda pq: anchors)


class StretchBreak(unittest.TestCase):
    def test_stretched_edge_to_a_free_neighbour_breaks_the_weld(self):
        s = weld_stub()
        pq = np.array([[0., 0, 0], [1., 0, 0], [2.4, 0, 0], [3.4, 0, 0]])        # edge 1-2 stretched to 1.4 > 1.25
        pqd = np.ones((4, 3))
        gp.GrapePeel._weld_update(s, pq, pqd)
        self.assertEqual(s.weld_on.tolist(), [True, False, False, False])
        self.assertEqual(s.stat['breaks'], 1)
        self.assertAlmostEqual(s.stat['max_stretch'], 1.4, places=6)        # float32, as the particle state is
        self.assertTrue(np.allclose(pq[0], [0, 0, 0]))                            # the remaining weld is snapped back to its anchor
        self.assertTrue(np.allclose(pqd[0], 0.)); self.assertTrue(np.allclose(pqd[2], 1.))

    def test_below_threshold_keeps_welds(self):
        s = weld_stub()
        pq = np.array([[0., 0, 0], [1., 0, 0], [2.2, 0, 0], [3.2, 0, 0]])
        gp.GrapePeel._weld_update(s, pq, np.zeros((4, 3)))
        self.assertEqual(s.weld_on.tolist(), [True, True, False, False])
        self.assertEqual(s.stat['breaks'], 0)

    def test_seam_welds_do_not_break(self):
        s = weld_stub(); s.seam_on[1] = True
        pq = np.array([[0., 0, 0], [1., 0, 0], [2.6, 0, 0], [3.6, 0, 0]])
        gp.GrapePeel._weld_update(s, pq, np.zeros((4, 3)))
        self.assertTrue(s.weld_on[1])

    def test_kernel_ratio_and_decision_match_the_numpy_expression_bit_for_bit(self):
        rng = np.random.default_rng(1)
        fp = rng.normal(size=(300, 3)).astype(np.float32)
        e = rng.integers(0, 300, size=(900, 2)); e = e[e[:, 0] != e[:, 1]]
        rest = rng.uniform(.3, 1.5, len(e)).astype(np.float32)
        ratio, over = gp._EdgeStretch(e, rest, 1.25)(fp)
        want = np.linalg.norm(fp[e[:, 0]] - fp[e[:, 1]], axis=1) / rest
        np.testing.assert_array_equal(ratio, want)
        np.testing.assert_array_equal(over, want > 1.25)
        self.assertTrue(over.any() and not over.all())

    def test_threshold_value(self):
        self.assertEqual(gp.GrapePeel.STRETCH_BREAK, 1.25)


class BoxDistance(unittest.TestCase):
    XF = np.r_[0., 0., 0., 0., 0., 0., 1.]

    def test_outside_inside_and_corner(self):
        half = np.array([1., 2., 3.])
        d = pm.sd_box(np.array([[3., 0, 0], [.5, 0, 0], [2., 3., 0], [0., 0., 0.]]), self.XF, half)
        self.assertAlmostEqual(d[0], 2.); self.assertAlmostEqual(d[1], -.5)
        self.assertAlmostEqual(d[2], np.sqrt(2.)); self.assertAlmostEqual(d[3], -1.)

    def test_world_xf_composes_body_and_shape_transforms(self):
        body = np.r_[1., 2., 3., *Rotation.from_euler('z', np.pi / 2).as_quat()]
        shape = np.r_[1., 0., 0., 0., 0., 0., 1.]
        xf = pm.world_xf(body, shape)
        self.assertTrue(np.allclose(xf[:3], [1., 3., 3.]))
        self.assertAlmostEqual(abs(float(Rotation.from_quat(xf[3:]).as_euler('xyz')[2])), np.pi / 2)

    def test_signed_distance_is_rotation_covariant(self):
        R = Rotation.from_euler('xyz', [.3, .5, -.2])
        xf = np.r_[.1, .2, .3, *R.as_quat()]
        half = np.array([.02, .03, .05])
        local = np.array([[.05, 0., 0.], [0., 0., .02]])
        world = xf[:3] + R.apply(local)
        self.assertTrue(np.allclose(pm.sd_box(world, xf, half), pm.sd_box(local, self.XF, half)))


class Contract(unittest.TestCase):
    def test_task_horizon_and_default_pose(self):
        self.assertEqual(gp.GrapePeel.max_episode_steps, 170)
        self.assertEqual(len(gp.GrapePeel.READY_POSE), 2)

    def test_vbd_without_self_contact(self):
        self.assertFalse(gp.GrapePeel.VBD['particle_enable_self_contact'])


if __name__ == '__main__':
    unittest.main()

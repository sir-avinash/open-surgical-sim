"""Contact and penetration meters, convex distance and the camera-relative tool angle check, on constructed geometry."""
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from vantage.validation import bipeg_meter, camera_checks, contact_meter


def box_vertices(centre, half):
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return np.asarray(centre, float) + c * np.asarray(half, float)


class ConvexDistance(unittest.TestCase):
    def test_separated_boxes(self):
        a, b = box_vertices([0, 0, 0], [.5, .5, .5]), box_vertices([2, 0, 0], [.5, .5, .5])
        self.assertAlmostEqual(bipeg_meter.convex_distance(a, b), 1., places=6)

    def test_diagonal_separation_is_euclidean(self):
        a, b = box_vertices([0, 0, 0], [.5, .5, .5]), box_vertices([2, 2, 0], [.5, .5, .5])
        self.assertAlmostEqual(bipeg_meter.convex_distance(a, b), np.hypot(1., 1.), places=6)

    def test_overlap_and_touching_are_zero(self):
        a = box_vertices([0, 0, 0], [.5, .5, .5])
        self.assertEqual(bipeg_meter.convex_distance(a, box_vertices([.4, 0, 0], [.5, .5, .5])), 0.)
        self.assertLess(bipeg_meter.convex_distance(a, box_vertices([1., 0, 0], [.5, .5, .5])), 1e-6)

    def test_symmetric_and_rotation_invariant(self):
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(3)
        a = box_vertices([0, 0, 0], [.3, .4, .5]); b = box_vertices([1.5, .7, .2], [.2, .2, .6])
        d = bipeg_meter.convex_distance(a, b)
        self.assertAlmostEqual(d, bipeg_meter.convex_distance(b, a), places=6)
        R = Rotation.random(random_state=5).as_matrix()
        self.assertAlmostEqual(d, bipeg_meter.convex_distance(a @ R.T, b @ R.T), places=6)
        self.assertGreater(d, 0.)

    def test_closest_point_on_a_segment(self):
        q, idx, w = bipeg_meter._closest_on_simplex(np.array([[1., 1., 0.], [-1., 1., 0.]]))
        self.assertTrue(np.allclose(q, [0., 1., 0.]) and np.allclose(w, [.5, .5]))


def table_scene(tool_bottom_z):
    """A table top (top face at z = 0) and a tool box whose lowest face sits at `tool_bottom_z`."""
    xml = f"""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="table_top" pos="0 0 -0.05"><geom type="box" size="1 1 0.05"/></body>
      <body name="psm_tool_gripper1_link" pos="0 0 {tool_bottom_z + .01}"><freejoint/><geom type="box" size=".02 .02 .01"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return SimpleNamespace(solver=SimpleNamespace(mj_model=m, mj_data=d), step=lambda *a, **k: 'stepped')


class ContactMeterTests(unittest.TestCase):
    def test_hovering_tool_has_positive_clearance_and_no_contact(self):
        meter = contact_meter.ContactMeter(table_scene(.004))
        row = meter.tick(0)
        self.assertAlmostEqual(row['clearance']['psm_tool_gripper1_link'], .004, places=6)
        self.assertEqual(meter.max_geom_depth, 0.)
        self.assertEqual(row['contact_depth'], 0.)
        self.assertEqual(meter.tool_support_contacts, 0)

    def test_penetrating_tool_reports_both_depths(self):
        meter = contact_meter.ContactMeter(table_scene(-.0015))
        meter.robot.solver.mj_data.ncon        # contacts exist after mj_forward
        row = meter.tick(7)
        self.assertAlmostEqual(meter.max_geom_depth, .0015, places=6)
        self.assertAlmostEqual(meter.max_contact_depth, .0015, places=4)
        self.assertEqual(meter.max_geom_at[0], 7)
        self.assertGreater(meter.tool_support_contacts, 0)
        self.assertLess(row['clearance']['psm_tool_gripper1_link'], 0.)

    def test_reset_clears_the_maxima(self):
        meter = contact_meter.ContactMeter(table_scene(-.001))
        meter.tick(0); meter.reset()
        self.assertEqual((meter.max_geom_depth, meter.ticks, meter.tick_log), (0., 0, []))

    def test_hook_measures_every_robot_step(self):
        robot = table_scene(.002)
        meter = contact_meter.ContactMeter(robot)
        meter.hook(lambda: 3)
        self.assertEqual(robot.step(), 'stepped')
        robot.step()
        self.assertEqual(meter.ticks, 2)
        self.assertEqual(meter.tick_log[-1]['step'], 3)

    def test_vertices_of_box_geoms(self):
        m = table_scene(.0).solver
        g = next(i for i in range(m.mj_model.ngeom) if 'tool_' in contact_meter._body_name(m.mj_model, i))
        v = contact_meter._verts(m.mj_model, m.mj_data, g)
        self.assertEqual(v.shape, (8, 3))
        self.assertAlmostEqual(float(v[:, 2].min()), 0., places=9)


class CameraChecks(unittest.TestCase):
    def test_angle_extremes(self):
        v = [0., 0., -1.]
        self.assertAlmostEqual(camera_checks.tool_view_angle([0, 0, -1], v), 0.)
        self.assertAlmostEqual(camera_checks.tool_view_angle([1, 0, 0], v), 90.)
        self.assertAlmostEqual(camera_checks.tool_view_angle([0, 0, 1], v), 180.)

    def test_rollout_camera_forward_is_unit_and_looks_down_toward_minus_x(self):
        f = camera_checks.rollout_camera_forward()
        self.assertAlmostEqual(float(np.linalg.norm(f)), 1.)
        self.assertLess(f[0], 0.); self.assertLess(f[2], 0.)
        self.assertAlmostEqual(float(np.degrees(np.arcsin(-f[2]))), 45., places=6)    # raised to the 45 degree minimum

    def test_forward_from_eye_target(self):
        self.assertTrue(np.allclose(camera_checks.forward_from_eye_target([1, 0, 0], [0, 0, 0]), [-1, 0, 0]))

    def test_summary_flags_a_tip_pointing_at_the_viewer(self):
        ok = [[{'shaft': 30., 'jaw': 40., 'hinge': 90., 'opening': 90.}]] * 3
        bad = ok + [[{'shaft': 30., 'jaw': 120., 'hinge': 90., 'opening': 90.}]]
        s_ok, s_bad = camera_checks.episode_summary(ok), camera_checks.episode_summary(bad)
        self.assertTrue(s_ok['ok']); self.assertFalse(s_bad['ok'])
        self.assertAlmostEqual(s_bad['fraction_over_limit'], .25)
        self.assertEqual(s_bad['max_angle_deg'], 120.)
        self.assertAlmostEqual(s_ok['fraction_over_margin'], 0.)


if __name__ == '__main__':
    unittest.main()

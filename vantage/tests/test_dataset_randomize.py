"""Randomization draws: ranges, determinism, independence from the task seed stream, and how they are applied to a MuJoCo model."""
import json
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from vantage.dataset import config as C, randomize as RZ

SEEDS = range(1000, 1060)


class Draws(unittest.TestCase):
    def test_same_arguments_same_draw_and_json_safe(self):
        a, b = RZ.draw('peg', 1003, 0), RZ.draw('peg', 1003, 0)
        self.assertEqual(a, b)
        self.assertEqual(json.loads(json.dumps(a)), a)

    def test_seed_draw_id_and_task_change_the_draw(self):
        base = RZ.draw('peg', 1000, 0)
        for other in (RZ.draw('peg', 1001, 0), RZ.draw('peg', 1000, 1), RZ.draw('bipeg', 1000, 0)):
            self.assertNotEqual(base['physics'], other['physics'])

    def test_rigid_physics_ranges(self):
        for task in ('peg', 'bipeg', 'needlepick', 'regrasp', 'pickplace'):
            for seed in SEEDS:
                ph = RZ.draw(task, seed)['physics']
                self.assertTrue(C.FRICTION_SCALE[0] <= ph['friction_scale'] <= C.FRICTION_SCALE[1])
                self.assertTrue(C.MASS_SCALE[0] <= ph['mass_scale'] <= C.MASS_SCALE[1])

    def test_rings_mass_and_grape_friction_are_not_randomised(self):
        for seed in SEEDS:
            self.assertEqual(RZ.draw('rings', seed)['physics']['mass_scale'], 1.0)
            ph = RZ.draw('grape', seed)['physics']
            self.assertEqual((ph['friction_scale'], ph['mass_scale']), (1.0, 1.0))
            self.assertTrue(C.GRAPE_STIFF_SCALE[0] <= ph['stiff_scale'] <= C.GRAPE_STIFF_SCALE[1])
            self.assertTrue(C.GRAPE_DAMP_SCALE[0] <= ph['damp_scale'] <= C.GRAPE_DAMP_SCALE[1])

    def test_scalars_cover_their_ranges(self):
        f = np.array([RZ.draw('peg', s)['physics']['friction_scale'] for s in range(2000, 2200)])
        lo, hi = C.FRICTION_SCALE
        self.assertGreater((f.max() - f.min()) / (hi - lo), .9)
        self.assertAlmostEqual(float(np.mean(np.log(f))), float(np.mean(np.log(C.FRICTION_SCALE))), delta=.08)      # log-uniform

    def test_tool_start_and_light_and_appearance_fields(self):
        for task, n in (('peg', 1), ('bipeg', 2)):
            d = RZ.draw(task, 1000)
            pre = np.array(d['tool_start']['preroll_xyz_action_units'])
            self.assertEqual(pre.shape, (C.PREROLL_ACTIONS, n, 3))
            self.assertLessEqual(float(np.abs(pre).max()), C.PREROLL_XYZ)
        for seed in SEEDS:
            d = RZ.draw('peg', seed)
            li, ap = d['light'], d['appearance']
            self.assertTrue(C.KEY_EL[0] <= li['key_elevation_deg'] <= C.KEY_EL[1] and 0 <= li['key_azimuth_deg'] <= 360)
            self.assertTrue(C.KEY_CCT[0] <= li['key_cct_K'] <= C.KEY_CCT[1])
            self.assertTrue(C.KEY_INTENSITY_SCALE[0] <= li['key_intensity_scale'] <= C.KEY_INTENSITY_SCALE[1])
            self.assertIn(ap['surface_kind'], set(C.SURFACE_KINDS))
            self.assertIn(ap['texture'], ('none', 'checker', 'noise'))
            self.assertTrue(C.OBJ_SAT[0] <= ap['obj_sat'] <= C.OBJ_SAT[1])

    def test_surface_kinds_follow_the_sampling_weights(self):
        kinds = [RZ.draw('peg', s)['appearance']['surface_kind'] for s in range(3000, 3400)]
        self.assertGreater(kinds.count('black'), kinds.count('teal'))
        self.assertEqual(set(kinds), set(C.SURFACE_KINDS))

    def test_colour_temperature_gives_a_normalised_warm_to_cool_ramp(self):
        warm, cool = np.array(RZ.cct_to_rgb(3500.)), np.array(RZ.cct_to_rgb(7500.))
        self.assertEqual((warm.max(), cool.max()), (1., 1.))
        self.assertGreater(warm[0], warm[2]); self.assertGreater(cool[2], warm[2])

    def test_dome_scale_range_and_wave_determinism(self):
        vals = [RZ.dome_scale(w) for w in range(60)]
        self.assertTrue(all(C.DOME_SCALE[0] <= v <= C.DOME_SCALE[1] for v in vals))
        self.assertEqual(RZ.dome_scale(5), RZ.dome_scale(5))
        self.assertGreater(len(set(vals)), 50)

    def test_noise_and_camera_seeds_are_stored(self):
        d = RZ.draw('peg', 1000)
        self.assertIsInstance(d['noise_seed'], int); self.assertIsInstance(d['camera_seed'], int)
        self.assertNotEqual(d['noise_seed'], d['camera_seed'])


XML = """<mujoco><worldbody>
  <body name="floor_block" pos="0 0 -1"><geom type="box" size="1 1 .1" friction="1 .005 .0001"/></body>
  <body name="needle" pos="0 0 .1"><freejoint/><geom type="box" size=".02 .02 .02" mass="0.2" friction="1 .005 .0001"/></body>
  <body name="other" pos=".5 0 .1"><freejoint/><geom type="box" size=".02 .02 .02" mass="0.3" friction="1 .005 .0001"/></body>
</worldbody></mujoco>"""


class ApplyPhysics(unittest.TestCase):
    def env(self):
        m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        # mjc_body_to_newton maps native body index -> newton body index; use identity shifted by one so the mapping is exercised
        mapping = np.arange(m.nbody) - 1
        solver = SimpleNamespace(mj_model=m, mj_data=d, mjc_body_to_newton=SimpleNamespace(numpy=lambda: mapping[None]))
        return SimpleNamespace(robot=SimpleNamespace(solver=solver)), m

    def test_friction_scales_every_geom_and_mass_only_the_objects(self):
        te, m = self.env()
        needle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'needle')
        other_mass = float(m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'other')])
        rec = RZ.apply_rigid_physics(te, dict(friction_scale=.8, mass_scale=1.2), [needle - 1])      # newton index of the needle body
        self.assertTrue(np.allclose(m.geom_friction[:, 0], np.sqrt(.8)))
        # regression: the solver's pair friction is the PRODUCT of the two geoms' values, so the effective pair value must equal the drawn scale (not its square)
        self.assertAlmostEqual(float(m.geom_friction[0, 0] * m.geom_friction[1, 0]), .8)
        self.assertAlmostEqual(float(m.body_mass[needle]), .2 * 1.2)
        self.assertEqual(float(m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'other')]), other_mass)
        self.assertEqual(rec['object_native_bodies'], [needle])
        self.assertAlmostEqual(rec['object_mass_after'][0] / rec['object_mass_before'][0], 1.2)
        self.assertAlmostEqual(rec['geom_friction_mean_after'] / rec['geom_friction_mean_before'], np.sqrt(.8))
        self.assertAlmostEqual((rec['geom_friction_mean_after'] / rec['geom_friction_mean_before']) ** 2, .8)
        self.assertEqual(rec['pair_friction_semantics'], 'product')

    def test_identity_scales_change_nothing(self):
        te, m = self.env()
        before = m.geom_friction.copy(), m.body_mass.copy()
        RZ.apply_rigid_physics(te, dict(friction_scale=1., mass_scale=1.), [1])
        self.assertTrue(np.allclose(m.geom_friction, before[0]) and np.allclose(m.body_mass, before[1]))

    def test_grape_overrides_scale_copies_not_the_class(self):
        from vantage.tasks.grape_peel import GrapePeel
        k0, kd0 = GrapePeel.GRAPE['k_mu'], GrapePeel.FLAP['tri_kd']
        ov = RZ.grape_overrides(dict(stiff_scale=1.5, damp_scale=.5))
        self.assertAlmostEqual(ov['GRAPE']['k_mu'], k0 * 1.5); self.assertAlmostEqual(ov['GRAPE']['k_lambda'], GrapePeel.GRAPE['k_lambda'] * 1.5)
        self.assertAlmostEqual(ov['FLAP']['tri_kd'], kd0 * .5); self.assertAlmostEqual(ov['FLAP']['tri_ke'], GrapePeel.FLAP['tri_ke'] * 1.5)
        self.assertEqual((GrapePeel.GRAPE['k_mu'], GrapePeel.FLAP['tri_kd']), (k0, kd0))
        self.assertEqual(ov['FRAME_EVERY'], C.TICKS_PER_FRAME)


class Config(unittest.TestCase):
    def test_registry_tables_agree(self):
        self.assertEqual(set(C.TASKS), set(C.N_TOOLS)); self.assertEqual(set(C.TASKS), set(C.ACTION_DIM)); self.assertEqual(set(C.TASKS), set(C.CAUSALITY))
        for t in C.TASKS:
            self.assertEqual(C.ACTION_DIM[t], 5 * C.N_TOOLS[t])
            self.assertTrue(C.CAUSALITY[t])
        self.assertIn('HIDDEN_ACTUATOR', C.CAUSALITY['grape'])
        self.assertEqual(sum(1 for t in C.TASKS if 'WELD_ASSISTED' in C.CAUSALITY[t]), 6)

    def test_split_pattern_is_eight_two_two(self):
        self.assertEqual([C.split_of(e) for e in range(12)], [0] * 8 + [1] * 2 + [2] * 2)

    def test_frame_timing(self):
        self.assertAlmostEqual(C.TICKS_PER_FRAME / 240., C.FRAME_DT)         # 240 Hz physics, one frame per 24 ticks = 10 Hz
        self.assertAlmostEqual(1. / C.FRAME_DT, 10.)


if __name__ == '__main__':
    unittest.main()


class RegisteredConstants(unittest.TestCase):
    def test_registered_thresholds_of_the_second_dataset_round(self):
        th = C.THRESHOLDS
        self.assertEqual((th['az_spread_deg_min'], th['el_spread_deg_min'], th['fov_spread_deg_min']), (120., 30., 25.))
        self.assertEqual((C.BALL_VISIBLE_MIN, C.BALL_GEOM_MIN, C.TARGET_RING_MIN_DISTINCT, C.MARKER_STRIDE_MAX), (0.85, 0.90, 4, 5))
        self.assertEqual((th['tip_reproj_median_px'], th['tip_reproj_p95_px'], th['oracle_success_min']), (1.0, 2.5, 0.90))      # G1 and S1 are unchanged

    def test_lift_command_and_grape_draw_has_no_stability_truncation(self):
        self.assertEqual(C.NEEDLEPICK_LIFT_CMD, 0.3)
        ph = RZ.draw('grape', 3000, 0)['physics']
        self.assertNotIn('damp_redraws', ph)
        self.assertTrue(C.GRAPE_DAMP_SCALE[0] <= ph['damp_scale'] <= C.GRAPE_DAMP_SCALE[1])      # a product bound was tried and falsified (see docs/dataset.md)

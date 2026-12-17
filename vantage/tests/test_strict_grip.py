"""Weld gating of the strict grips: per-jaw strict contact detection on a real MuJoCo scene and the drop rule on synthetic contact sequences."""
import unittest
from unittest import mock

import mujoco
import numpy as np

from surgical_sim.backends.bounded_weld import BoundedWeld
from vantage.tasks import strict_grip as sg


def scene(gap_a, margin=0.):
    """Object box at the origin; jaw A beside it at the given surface gap (negative = overlap); jaw B far away."""
    half = .01
    xml = f"""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="obj"><freejoint/><geom type="box" size="{half} {half} {half}" margin="{margin}"/></body>
      <body name="jawA" pos="{2 * half + gap_a} 0 0"><freejoint/><geom type="box" size="{half} {half} {half}" margin="{margin}"/></body>
      <body name="jawB" pos="0.3 0 0"><freejoint/><geom type="box" size="{half} {half} {half}"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('obj', 'jawA', 'jawB')}
    return m, d, ids


class JawStrict(unittest.TestCase):
    def test_overlap_counts_and_far_jaw_does_not(self):
        m, d, ids = scene(-1e-4)
        self.assertEqual(sg.jaw_strict(m, d, ids['obj'], [ids['jawA'], ids['jawB']]), [True, False])

    def test_contact_inside_tolerance_counts(self):
        m, d, ids = scene(5e-4, margin=2e-3)           # contact reported at 0.5 mm, tolerance is 1 mm (sim units 1e-3)
        self.assertEqual(sg.jaw_strict(m, d, ids['obj'], [ids['jawA']]), [True])

    def test_contact_outside_tolerance_does_not(self):
        m, d, ids = scene(2e-3, margin=3e-3)           # the engine reports it (margin) but it is farther than GEO_TOL
        self.assertGreater(d.ncon, 0)
        self.assertEqual(sg.jaw_strict(m, d, ids['obj'], [ids['jawA']]), [False])

    def test_object_must_be_the_other_body(self):
        m, d, ids = scene(-1e-4)
        self.assertEqual(sg.jaw_strict(m, d, ids['jawB'], [ids['jawA']]), [False])

    def test_tolerance_argument(self):
        m, d, ids = scene(2e-3, margin=3e-3)
        self.assertEqual(sg.jaw_strict(m, d, ids['obj'], [ids['jawA']], tol=5e-3), [True])


class WeldGate(unittest.TestCase):
    """StrictGripWeld.constraint_rows is the per-tick gate: both jaws must touch, `grace` misses in a row drop the weld."""

    def weld(self, sequence, grace=3, cap=10.):
        seq = iter(sequence)
        patches = [mock.patch.object(BoundedWeld, '__init__', lambda self, robot, parent, child, max_force=20.: setattr(self, 'max_force', max_force) or setattr(self, 'active', True)),
                   mock.patch.object(BoundedWeld, 'constraint_rows', lambda self, dt: ('rows', self.max_force)),
                   mock.patch.object(BoundedWeld, 'release', lambda self: setattr(self, 'active', False))]
        for p in patches:
            p.start(); self.addCleanup(p.stop)
        return sg.StrictGripWeld(None, 0, 1, 5, [6, 7], max_force=cap, grace=grace, contact_fn=lambda: next(seq))

    def run_ticks(self, w, n):
        return [w.constraint_rows(1 / 240.)[1] for _ in range(n)]

    def test_holds_while_both_jaws_touch(self):
        w = self.weld([[True, True]] * 10)
        self.assertEqual(self.run_ticks(w, 10), [10.] * 10)
        self.assertTrue(w.active and not w.dropped)
        self.assertEqual((w.ticks, w.ticks_both, w.max_miss_run), (10, 10, 0))

    def test_drops_after_exactly_grace_consecutive_misses(self):
        w = self.weld([[True, True], [True, False], [False, False], [True, False], [True, True]], grace=3)
        caps = self.run_ticks(w, 4)
        self.assertEqual(caps, [10., 10., 10., 0.])        # third miss in a row: the rows of that very solve already carry no force
        self.assertTrue(w.dropped and not w.active)
        self.assertEqual(w.drop_tick, 4)
        self.assertEqual(w.summary()['dropped'], True)

    def test_short_dropouts_are_tolerated_and_reset(self):
        pattern = [[True, True], [False, True], [True, True], [True, False], [False, False], [True, True]]
        w = self.weld(pattern, grace=3)
        self.run_ticks(w, 6)
        self.assertFalse(w.dropped)
        self.assertEqual(w.max_miss_run, 2)
        self.assertEqual(w.ticks_both, 3)

    def test_grace_one_drops_on_first_miss(self):
        w = self.weld([[True, True], [True, False]], grace=1)
        self.assertEqual(self.run_ticks(w, 2), [10., 0.])

    def test_constants_match_the_documented_gate(self):
        self.assertEqual(sg.GRACE, 3)
        self.assertAlmostEqual(sg.GEO_TOL, 1e-3)

    def test_default_contact_function_reads_jaw_strict(self):
        calls = []
        with mock.patch.object(sg, 'jaw_strict', lambda *a, **k: calls.append(a) or [True, True]):
            for p in (mock.patch.object(BoundedWeld, '__init__', lambda self, *a, **k: setattr(self, 'active', True)),
                      mock.patch.object(BoundedWeld, 'constraint_rows', lambda self, dt: None)):
                p.start(); self.addCleanup(p.stop)
            w = sg.StrictGripWeld(None, 0, 1, 5, [6, 7])
            w.model, w.data = 'M', 'D'
            w.constraint_rows(.1)
        self.assertEqual(calls, [('M', 'D', 5, [6, 7])])


class FormationDecisions(unittest.TestCase):
    """When a weld may be created: the pure decisions of the three strict environments (the physics that feeds them is not involved)."""
    def test_peg_needs_every_condition(self):
        ok = dict(weld_cap=10., grip_cmd=-.5, requirement_met=True, strict_flags=[True, True])
        self.assertTrue(sg.may_form(**ok))
        self.assertFalse(sg.may_form(**{**ok, 'weld_cap': 0.}))             # cap 0: friction only, never a weld
        self.assertFalse(sg.may_form(**{**ok, 'grip_cmd': 0.}))             # jaws not closing (strictly negative command)
        self.assertFalse(sg.may_form(**{**ok, 'grip_cmd': .5}))
        self.assertFalse(sg.may_form(**{**ok, 'requirement_met': False}))   # object not lifted yet
        self.assertFalse(sg.may_form(**{**ok, 'strict_flags': [True, False]}))
        self.assertFalse(sg.may_form(**{**ok, 'strict_flags': [False, False]}))

    def test_bipeg_ready_and_dwell(self):
        self.assertTrue(sg.bipeg_ready(-.5, True, [True, True]))
        self.assertFalse(sg.bipeg_ready(0., True, [True, True])); self.assertFalse(sg.bipeg_ready(-.5, False, [True, True]))
        self.assertFalse(sg.bipeg_ready(-.5, True, [True, False]))
        d = 0
        for ready in (True, True, False, True):
            d = sg.next_dwell(d, ready)
        self.assertEqual(d, 1)

    def test_bipeg_forms_only_after_the_dwell_and_never_over_an_existing_weld(self):
        for dwell, form_dwell, expect in ((2, 3, False), (3, 3, True), (4, 3, True), (1, 1, True), (0, 1, False)):
            self.assertEqual(sg.bipeg_forms(False, 10., True, dwell, form_dwell), expect, (dwell, form_dwell))
        self.assertFalse(sg.bipeg_forms(True, 10., True, 9, 3))             # an arm that already holds a weld
        self.assertFalse(sg.bipeg_forms(False, 0., True, 9, 3))             # cap 0
        self.assertFalse(sg.bipeg_forms(False, 10., False, 9, 3))           # not ready this action

    def test_pickplace_object_is_eligible_only_with_both_jaws_or_when_already_attached(self):
        self.assertEqual(sg.gate_height(.07, False, [True, True]), .07)
        self.assertEqual(sg.gate_height(.07, False, [True, False]), -np.inf)
        self.assertEqual(sg.gate_height(.07, False, [False, False]), -np.inf)
        self.assertEqual(sg.gate_height(.07, True, [False, False]), .07)


class Factories(unittest.TestCase):
    def test_factories_exist_and_name_the_three_strict_tasks(self):
        for name in ('make_peg', 'make_bipeg', 'make_pickplace'):
            self.assertTrue(callable(getattr(sg, name)))


if __name__ == '__main__':
    unittest.main()

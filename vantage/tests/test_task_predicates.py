"""The success predicates of the seven tasks on synthetic inputs, each threshold tested just inside and just outside.

Predicates that live inside an environment method are exercised through the pure helpers they call (`centre_ok`, `handover_ok`, `v3_ok`,
`strip_ok`, ...); the simulator-side measurements that feed them (poses, contacts) need physics and are covered by the episode smoke tests.
"""
import unittest

import numpy as np

from surgical_sim.tasks import peg_board_bimanual_rl as bipeg_rl
from surgical_sim.tasks import pick_and_place_rl as pp_rl
from surgical_sim.tasks.contracts import success
from vantage.tasks import grape_peel as gp
from vantage.tasks import needle_pick_centre as pc
from vantage.tasks import needle_regrasp_blunt_tipup as rg
from vantage.tasks import needle_rings_regrasp_v3 as v3

E = 1e-9


class PegPredicate(unittest.TestCase):
    """PegTransfer: block xy within 5 mm and height within 4 mm of the goal (unscaled), strict inequalities, scale 5."""
    goal = np.zeros(3)

    def ok(self, dxy=0., dz=0., s=5.):
        return bool(success(self.goal + [dxy, 0., dz], self.goal, scale=s, kind='peg'))

    def test_inside_and_outside_xy(self):
        self.assertTrue(self.ok(dxy=.005 * 5 - E)); self.assertFalse(self.ok(dxy=.005 * 5))
        self.assertTrue(self.ok(dxy=-(.005 * 5 - E))); self.assertFalse(self.ok(dxy=.05))

    def test_inside_and_outside_height_two_sided(self):
        self.assertTrue(self.ok(dz=.004 * 5 - E)); self.assertFalse(self.ok(dz=.004 * 5))
        self.assertTrue(self.ok(dz=-(.004 * 5 - E))); self.assertFalse(self.ok(dz=-.004 * 5))

    def test_tolerances_scale_with_the_environment_scale(self):
        self.assertTrue(self.ok(dxy=.005 * 2 - E, s=2.)); self.assertFalse(self.ok(dxy=.005 * 2, s=2.))

    def test_shape_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            success(np.zeros(3), np.zeros(2), kind='peg')


class BiPegPredicate(unittest.TestCase):
    """BiPeg: Euclidean distance of the transferred object to its goal below .025 (sim units)."""
    def test_threshold(self):
        g = np.zeros(3)
        self.assertEqual(float(bipeg_rl.is_success(np.array([.025 - E, 0, 0]), g)), 1.)
        self.assertEqual(float(bipeg_rl.is_success(np.array([.025, 0, 0]), g)), 0.)
        self.assertEqual(float(bipeg_rl.is_success(np.array([0, 0, -.025]), g)), 0.)
        self.assertEqual(float(bipeg_rl.is_success(np.array([.015, .015, .0]), g)), 1.)     # 3-D norm .0212


class PickAndPlacePredicate(unittest.TestCase):
    """PickAndPlace: both objects within .053 of their own goals (6-vector, two 3-vectors)."""
    g = np.zeros(6)

    def ok(self, d1=0., d2=0.):
        a = self.g.copy(); a[0] += d1; a[4] += d2
        return float(pp_rl.is_success(a, self.g))

    def test_thresholds(self):
        self.assertEqual(self.ok(.053 - E, .053 - E), 1.)
        self.assertEqual(self.ok(.053, 0.), 0.); self.assertEqual(self.ok(0., .053), 0.)

    def test_one_object_in_place_is_not_enough(self):
        self.assertEqual(self.ok(.0, .2), 0.); self.assertEqual(self.ok(.2, .0), 0.)

    def test_shape_is_checked(self):
        with self.assertRaises(ValueError):
            pp_rl.is_success(np.zeros(3), np.zeros(3))
        with self.assertRaises(ValueError):
            pp_rl.is_success(np.zeros(6), np.zeros(5))


class NeedlePickPredicate(unittest.TestCase):
    base = dict(held=True, com_h=pc.MIN_COM_H, low_h=pc.MIN_LOW_H, px_err=pc.MAX_PIXEL, tip_up_deg=pc.MAX_TIP_UP_DEG)

    def ok(self, **kw):
        return pc.centre_ok(**{**self.base, **kw})

    def test_shipped_thresholds(self):
        self.assertEqual((pc.MIN_COM_H, pc.MIN_LOW_H, pc.MAX_PIXEL, pc.MAX_TIP_UP_DEG, pc.HOLD_STEPS), (.18, .10, 25., 15., 4))

    def test_every_threshold_inclusive_just_inside_just_outside(self):
        self.assertTrue(self.ok())
        self.assertFalse(self.ok(com_h=pc.MIN_COM_H - E)); self.assertTrue(self.ok(com_h=pc.MIN_COM_H + E))
        self.assertFalse(self.ok(low_h=pc.MIN_LOW_H - E)); self.assertTrue(self.ok(low_h=pc.MIN_LOW_H + E))
        self.assertFalse(self.ok(px_err=pc.MAX_PIXEL + E)); self.assertTrue(self.ok(px_err=pc.MAX_PIXEL - E))
        self.assertFalse(self.ok(tip_up_deg=pc.MAX_TIP_UP_DEG + E)); self.assertTrue(self.ok(tip_up_deg=0.))

    def test_needle_must_be_held(self):
        self.assertFalse(self.ok(held=False))

    def test_hold_counter_needs_consecutive_steps(self):
        h = 0
        for ok in (True, True, True, False, True, True, True):
            h = pc.hold_count(h, ok)
        self.assertEqual(h, 3); self.assertLess(h, pc.HOLD_STEPS)
        h = pc.hold_count(h, True)
        self.assertGreaterEqual(h, pc.HOLD_STEPS)


class RegraspPredicate(unittest.TestCase):
    base = dict(holds=True, activated_arm=1, tool2_jaws=[True, True], tool1_jaws=[False, False], arc_a_deg=rg.BLUNT_MIN_A, dist=rg.GRASP_DIST_MAX,
                tip_up_deg=rg.TIP_UP_MAX_DEG, tip_above_blunt=rg.TIP_ABOVE_BLUNT_MIN, ordered=True, steady=True)

    def ok(self, **kw):
        return rg.handover_ok(**{**self.base, **kw})

    def test_shipped_thresholds(self):
        self.assertEqual((rg.BLUNT_MIN_A, rg.GRASP_DIST_MAX, rg.TIP_UP_MAX_DEG, rg.TIP_ABOVE_BLUNT_MIN, rg.STEADY_MAX, rg.HOLD_STEPS),
                         (30., .03, 10., .17, .004, 5))

    def test_boundaries(self):
        self.assertTrue(self.ok())
        self.assertFalse(self.ok(arc_a_deg=rg.BLUNT_MIN_A - E))
        self.assertFalse(self.ok(dist=rg.GRASP_DIST_MAX + E)); self.assertTrue(self.ok(dist=rg.GRASP_DIST_MAX - E))
        self.assertFalse(self.ok(tip_up_deg=rg.TIP_UP_MAX_DEG + E))
        self.assertFalse(self.ok(tip_above_blunt=rg.TIP_ABOVE_BLUNT_MIN - E))

    def test_who_holds_what(self):
        self.assertFalse(self.ok(holds=False)); self.assertFalse(self.ok(activated_arm=0)); self.assertFalse(self.ok(activated_arm=-1))
        self.assertFalse(self.ok(tool2_jaws=[True, False]))                 # tool 2 needs both jaws on the needle
        self.assertFalse(self.ok(tool1_jaws=[False, True]))                 # tool 1 must not touch it any more

    def test_order_and_steadiness(self):
        self.assertFalse(self.ok(ordered=False)); self.assertFalse(self.ok(steady=False))

    def test_handover_event_order(self):
        ev = lambda *e: [dict(event=n, arm=a) for n, a in e]
        self.assertTrue(rg.handover_ordered(ev(('release', 0), ('stabilize', 1))))
        self.assertTrue(rg.handover_ordered(ev(('contact_activation', 1), ('release', 0))))
        self.assertFalse(rg.handover_ordered(ev(('release', 0))))
        self.assertFalse(rg.handover_ordered(ev(('stabilize', 1))))
        self.assertFalse(rg.handover_ordered(ev(('release', 1), ('stabilize', 0))))        # wrong arms
        self.assertFalse(rg.handover_ordered([]))

    def test_steady_is_strictly_below_the_limit_and_needs_a_previous_step(self):
        self.assertFalse(rg.is_steady([0, 0, 0], None))
        self.assertTrue(rg.is_steady([rg.STEADY_MAX - E, 0, 0], [0, 0, 0]))
        self.assertFalse(rg.is_steady([rg.STEADY_MAX, 0, 0], [0, 0, 0]))


class RingsPredicate(unittest.TestCase):
    base = dict(holder=0, jaw_touch=[True, False], arc_a_deg=v3.BLUNT_MIN_A, dist=v3.GRASP_DIST_MAX, tip_up_deg=v3.TIP_UP_MAX_DEG, ordered=True,
                pull_done_step=40, hand2_margin=v3.HOOP_MARGIN_MIN, above=.0101, hold2=0, steady=True)

    def ok(self, **kw):
        return v3.v3_ok(**{**self.base, **kw})

    def test_shipped_thresholds(self):
        self.assertEqual((v3.HOOP_MARGIN_MIN, v3.BLUNT_MIN_A, v3.GRASP_DIST_MAX, v3.TIP_UP_MAX_DEG, v3.HOLD_STEPS), (.03, 30., .03, 10., 5))

    def test_boundaries(self):
        self.assertTrue(self.ok())
        self.assertFalse(self.ok(hand2_margin=v3.HOOP_MARGIN_MIN - E)); self.assertFalse(self.ok(hand2_margin=None))
        self.assertFalse(self.ok(above=.01)); self.assertTrue(self.ok(above=.01 + 1e-6))      # strictly above the ring top
        self.assertFalse(self.ok(arc_a_deg=v3.BLUNT_MIN_A - E)); self.assertFalse(self.ok(dist=v3.GRASP_DIST_MAX + E))
        self.assertFalse(self.ok(tip_up_deg=v3.TIP_UP_MAX_DEG + E))

    def test_through_the_ring_requires_the_pull_to_have_completed(self):
        self.assertFalse(self.ok(pull_done_step=None))
        self.assertTrue(self.ok(pull_done_step=0))                           # step 0 is a recorded pull

    def test_holder_and_jaws(self):
        self.assertFalse(self.ok(holder=1)); self.assertFalse(self.ok(holder=-1))
        self.assertFalse(self.ok(jaw_touch=[False, False])); self.assertFalse(self.ok(jaw_touch=[True, True]))

    def test_order_steady_and_hold2(self):
        self.assertFalse(self.ok(ordered=False)); self.assertFalse(self.ok(steady=False)); self.assertFalse(self.ok(hold2=-1))

    def test_handover_order_needs_both_receiver_welds(self):
        h = lambda f, t, w: dict({'from': f, 'to': t}, receiver_weld_present_before_release=w)
        good = [h('right', 'left', True), h('left', 'right', True)]
        self.assertTrue(v3.handovers_ordered(good))
        self.assertFalse(v3.handovers_ordered(good[:1])); self.assertFalse(v3.handovers_ordered([]))
        self.assertFalse(v3.handovers_ordered([h('right', 'left', True), h('left', 'right', False)]))
        self.assertFalse(v3.handovers_ordered([h('left', 'right', True), h('right', 'left', True)]))
        self.assertFalse(v3.handovers_ordered([{'from': 'right', 'to': 'left'}, good[1]]))      # missing flag

    def test_target_ring_choice_is_seeded_and_inside_the_pool(self):
        picks = {v3.random_target_ring(s) for s in range(40)}
        self.assertTrue(picks <= set(v3.RING_IDS)); self.assertGreater(len(picks), 1)
        self.assertEqual(v3.random_target_ring(7), v3.random_target_ring(7))
        self.assertEqual(v3.random_target_ring(3, pool=(9,)), 9)


class GrapePredicate(unittest.TestCase):
    A, D = gp.GrapePeel.AREA_FRAC, gp.GrapePeel.GRAPE_DISP_MAX

    def ok(self, frac=None, tool=True, disp=0., intact=True):
        return gp.strip_ok(self.A if frac is None else frac, tool, disp, intact, self.A, self.D)

    def test_shipped_thresholds(self):
        self.assertEqual((self.A, self.D, gp.GrapePeel.HOLD_ACTIONS), (.70, .004, 3))

    def test_boundaries(self):
        self.assertTrue(self.ok()); self.assertFalse(self.ok(frac=self.A - E))
        self.assertTrue(self.ok(disp=self.D)); self.assertFalse(self.ok(disp=self.D + E))
        self.assertFalse(self.ok(tool=False)); self.assertFalse(self.ok(intact=False))

    def test_latch_needs_consecutive_actions_then_stays_true(self):
        hold, latched = 0, False
        for ok in (True, True, False, True, True):
            hold, latched = gp.latch(hold, ok, latched, 3)
        self.assertFalse(latched); self.assertEqual(hold, 2)
        hold, latched = gp.latch(hold, True, latched, 3)
        self.assertTrue(latched)
        hold, latched = gp.latch(hold, False, latched, 3)                      # a later failing action does not unlatch
        self.assertTrue(latched); self.assertEqual(hold, 0)


if __name__ == '__main__':
    unittest.main()

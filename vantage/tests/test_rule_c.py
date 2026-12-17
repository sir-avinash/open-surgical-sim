"""Rule C strict success, carry-drop and retreat-penetration judgements on crafted traces (no physics).

Every threshold is the shipped one (`vantage.validation.rule_c`, `causality_meter.THRESHOLDS`); each boundary is tested just inside and
just outside.
"""
import copy
import unittest

import numpy as np

from vantage.validation import rule_c as RC
from vantage.validation.causality_meter import THRESHOLDS

THR = THRESHOLDS['speed_thr_mm_s_per_task']
EPS = 1e-9


def good_action(task):
    a = dict(weld=False, ins=[False], success=True, wspeed=[0.], w=[0.], tick=1)
    if task in ('peg', 'bipeg'):
        a['dz_m'] = 0.
    else:
        a['plate'] = [dict(touch=True, bottom_mm=0.5), dict(touch=True, bottom_mm=0.5)]
    return a


def trace(task, n=8):
    return [good_action(task) for _ in range(n)]


def verdict(task, acts, extra=RC.EXTRA, **kw):
    kw.setdefault('released', True); kw.setdefault('oracle_done', True); kw.setdefault('handover_confirmed', True)
    return RC.rule_c(acts, task, THR[task], extra, **kw)


class Constants(unittest.TestCase):
    def test_shipped_constants(self):
        self.assertEqual((RC.EXTRA, RC.JUDGE, RC.CARRY_LOSS_TICKS), (5, 4, 24))
        self.assertEqual(RC.DZ_TOL, {'peg': .0006, 'bipeg': .0007})
        self.assertEqual(RC.PLATE_BOTTOM_MM, 2.)
        self.assertEqual(RC.W_TOL['peg'], .5)

    def test_speed_limit_is_the_smaller_of_meter_threshold_and_task_tolerance(self):
        self.assertAlmostEqual(RC.speed_limit_mm_s('peg', THR['peg']), THR['peg'])           # meter threshold 2.34 < 5.0
        self.assertAlmostEqual(RC.speed_limit_mm_s('bipeg', THR['bipeg']), THR['bipeg'])
        self.assertAlmostEqual(RC.speed_limit_mm_s('pickplace', THR['pickplace']), 2.0)      # task tolerance 2.0 < meter 29.6


class SuccessPath(unittest.TestCase):
    def test_clean_trace_passes_for_every_task(self):
        for task in ('peg', 'bipeg', 'pickplace'):
            self.assertTrue(verdict(task, trace(task)), task)

    def test_only_the_last_judge_actions_count(self):
        acts = trace('peg')
        for a in acts[:-RC.JUDGE]:
            a['success'] = False; a['weld'] = True                 # failures before the judged window are ignored
        self.assertTrue(verdict('peg', acts))
        acts[-RC.JUDGE]['success'] = False                        # the first judged action
        self.assertFalse(verdict('peg', acts))

    def test_episode_that_ended_before_the_judged_window_fails(self):
        self.assertFalse(verdict('peg', trace('peg'), extra=RC.EXTRA - 1))
        self.assertFalse(verdict('peg', trace('peg', RC.JUDGE - 1)))
        self.assertTrue(verdict('peg', trace('peg', RC.JUDGE)))
        self.assertFalse(verdict('peg', []))

    def test_per_task_requirements(self):
        self.assertFalse(verdict('peg', trace('peg'), released=False))
        self.assertFalse(verdict('bipeg', trace('bipeg'), oracle_done=False))
        self.assertFalse(verdict('bipeg', trace('bipeg'), handover_confirmed=False))
        self.assertFalse(verdict('pickplace', trace('pickplace'), oracle_done=False))
        # requirements of other tasks do not apply
        self.assertTrue(verdict('peg', trace('peg'), oracle_done=False, handover_confirmed=False))
        self.assertTrue(verdict('pickplace', trace('pickplace'), released=False, handover_confirmed=False))

    def test_unknown_task_never_passes_the_action_check(self):
        a = good_action('peg')
        RC.V_TOL['x'] = 1.; RC.W_TOL['x'] = 1.
        try:
            self.assertFalse(RC.action_ok(a, 'x', 1.))
        finally:
            del RC.V_TOL['x'], RC.W_TOL['x']


class Failures(unittest.TestCase):
    def fail_last(self, task, **change):
        acts = trace(task)
        acts[-1].update(change)
        return verdict(task, acts)

    def test_weld_still_active_after_release(self):
        for task in ('peg', 'bipeg', 'pickplace'):
            self.assertFalse(self.fail_last(task, weld=True), task)

    def test_instrument_still_touching_the_object(self):
        for task in ('peg', 'bipeg', 'pickplace'):
            self.assertFalse(self.fail_last(task, ins=[False, True]), task)

    def test_env_predicate_false(self):
        for task in ('peg', 'bipeg', 'pickplace'):
            self.assertFalse(self.fail_last(task, success=False), task)

    def test_object_not_steady(self):
        for task in ('peg', 'bipeg', 'pickplace'):
            lim = RC.speed_limit_mm_s(task, THR[task])
            self.assertTrue(self.fail_last(task, wspeed=[lim]) is True, task)           # exactly at the limit is steady (strict >)
            self.assertFalse(self.fail_last(task, wspeed=[lim + 1e-6]), task)
            self.assertFalse(self.fail_last(task, wspeed=[0., lim + 1.]), task)         # any judged object over the limit

    def test_angular_speed_limit_peg_and_bipeg_only(self):
        for task in ('peg', 'bipeg'):
            self.assertTrue(self.fail_last(task, w=[.5]), task)
            self.assertFalse(self.fail_last(task, w=[.5 + 1e-6]), task)
        self.assertTrue(self.fail_last('pickplace', w=[1e3]))

    def test_seated_height_after_release_peg(self):
        self.assertTrue(self.fail_last('peg', dz_m=.0006 - EPS))
        self.assertFalse(self.fail_last('peg', dz_m=.0006))              # strict <
        self.assertTrue(self.fail_last('peg', dz_m=-.01))                # below seated height is not penalised for the peg

    def test_seated_height_after_release_bipeg_is_two_sided(self):
        self.assertTrue(self.fail_last('bipeg', dz_m=.0007 - EPS))
        self.assertTrue(self.fail_last('bipeg', dz_m=-.0007 + EPS))
        self.assertFalse(self.fail_last('bipeg', dz_m=.0007))
        self.assertFalse(self.fail_last('bipeg', dz_m=-.0007))

    def test_pickplace_plate_contact_and_height(self):
        ok = lambda touch, mm: verdict('pickplace', trace_with_plate(touch, mm))
        self.assertTrue(ok(True, 2.))                                    # <= 2 mm
        self.assertFalse(ok(True, 2. + 1e-9))
        self.assertFalse(ok(False, 0.))                                  # floating at the right height is not on the plate

    def test_pickplace_needs_both_objects_on_their_plates(self):
        acts = trace('pickplace'); acts[-1]['plate'][1]['touch'] = False
        self.assertFalse(verdict('pickplace', acts))

    def test_dropped_object_after_release_fails(self):
        acts = trace('peg')
        acts[-2]['success'] = False; acts[-2]['dz_m'] = .004             # fell off the peg during the judged window
        self.assertFalse(verdict('peg', acts))

    def test_a_judged_failure_anywhere_in_the_window_fails(self):
        for i in range(1, RC.JUDGE + 1):
            acts = trace('bipeg'); acts[-i]['weld'] = True
            self.assertFalse(verdict('bipeg', acts), i)

    def test_inputs_are_not_mutated(self):
        acts = trace('pickplace'); before = copy.deepcopy(acts)
        verdict('pickplace', acts)
        self.assertEqual(acts, before)


def trace_with_plate(touch, mm):
    acts = trace('pickplace')
    for p in acts[-1]['plate']:
        p['touch'] = touch; p['bottom_mm'] = mm
    return acts


def carry_inputs(task, T=80, n=1, lift_at=10, hold=('transport',)):
    """An object lifted at tick `lift_at` and carried through `hold` phases; both jaws on it, nothing else."""
    phases = ['approach'] * lift_at + [hold[0]] * (T - lift_at)
    z = [np.r_[np.zeros(lift_at), np.ones(T - lift_at) * .1] for _ in range(n)]
    both = [[np.array([True]) for _ in range(n)] for _ in range(T)]
    sup = [[False] * n for _ in range(T)]
    return phases, [0] * T, both, sup, z, n


def lose_grip(inp, start, length, support=False, obj=0):
    phases, ks, both, sup, z, n = inp
    for t in range(start, start + length):
        both[t][obj] = np.array([False])
        sup[t][obj] = support
    return inp


class CarryDrop(unittest.TestCase):
    def runs(self, task, inp):
        return RC.carry_loss_runs(task, *inp)

    def test_continuous_grip_has_no_loss(self):
        for task in ('peg', 'bipeg', 'pickplace'):
            self.assertEqual(self.runs(task, carry_inputs(task, hold=(RC.HOLD_PHASE[task][0],))), [0], task)

    def test_loss_boundary_is_24_ticks(self):
        inp = lose_grip(carry_inputs('peg'), 30, 23)
        self.assertEqual(self.runs('peg', inp), [23]); self.assertFalse(RC.is_drop([23]))
        inp = lose_grip(carry_inputs('peg'), 30, 24)
        self.assertEqual(self.runs('peg', inp), [24]); self.assertTrue(RC.is_drop([24]))

    def test_drop_is_flagged_only_when_the_object_is_unsupported(self):
        inp = lose_grip(carry_inputs('peg'), 30, 40, support=True)
        self.assertEqual(self.runs('peg', inp), [0])                     # resting on the board / peg is not a drop

    def test_loss_before_the_lift_or_after_the_hold_phases_is_ignored(self):
        inp = lose_grip(carry_inputs('peg'), 0, 8)                       # before the lift (z not yet above start + 25 mm sim)
        self.assertEqual(self.runs('peg', inp), [0])
        phases, ks, both, sup, z, n = carry_inputs('peg')
        phases = phases[:50] + ['release'] * 30
        lose_grip((phases, ks, both, sup, z, n), 55, 25)
        self.assertEqual(self.runs('peg', (phases, ks, both, sup, z, n)), [0])

    def test_lift_threshold_is_25_sim_units_mm(self):
        inp = carry_inputs('peg')
        inp[4][0][10:] = RC.LIFT_MARGIN                                  # exactly at the margin: not lifted
        lose_grip(inp, 30, 30)
        self.assertEqual(self.runs('peg', inp), [0])
        inp = carry_inputs('peg'); inp[4][0][10:] = RC.LIFT_MARGIN + 1e-6; lose_grip(inp, 30, 30)
        self.assertEqual(self.runs('peg', inp), [30])

    def test_a_regrip_resets_the_run(self):
        inp = lose_grip(lose_grip(carry_inputs('peg'), 20, 20), 41, 20)
        self.assertEqual(self.runs('peg', inp), [20])

    def test_pickplace_only_counts_ticks_of_the_object_being_worked_on(self):
        phases, ks, both, sup, z, n = carry_inputs('pickplace', n=2, hold=('lift',))
        ks = [0] * 40 + [1] * 40
        lose_grip((phases, ks, both, sup, z, n), 45, 30, obj=0)           # object 0 loses grip while the oracle works on object 1
        lose_grip((phases, ks, both, sup, z, n), 45, 30, obj=1)
        self.assertEqual(RC.carry_loss_runs('pickplace', phases, ks, both, sup, z, n), [0, 30])

    def test_second_jaw_pair_holding_counts_as_held(self):
        phases, ks, both, sup, z, n = carry_inputs('bipeg', hold=('transport',))
        for t in range(30, 70):
            both[t][0] = np.array([False, True])                          # arm 0 lost it, arm 1 holds it
        self.assertEqual(RC.carry_loss_runs('bipeg', phases, ks, both, sup, z, n), [0])


class RetreatPenetration(unittest.TestCase):
    def test_without_a_release_nothing_is_reported(self):
        self.assertEqual(RC.retreat_penetration(np.ones(10), np.ones(10), []), (None, None))

    def test_only_ticks_from_the_first_release_on_count(self):
        pen = np.array([.5, 0, 0, .001, 0, .002, 0.]); obj = np.array([.9, 0, 0, 0, 0, .003, .001])
        self.assertEqual(RC.retreat_penetration(pen, obj, [3, 5]), (.002, .003))
        self.assertEqual(RC.retreat_penetration(pen, obj, [6, 3]), (.002, .003))      # earliest release wins
        self.assertEqual(RC.retreat_penetration(pen, obj, [6]), (0., .001))

    def test_penetration_before_the_release_is_ignored(self):
        pen = np.r_[1., np.zeros(9)]
        self.assertEqual(RC.retreat_penetration(pen, np.zeros(10), [1]), (0., 0.))


if __name__ == '__main__':
    unittest.main()

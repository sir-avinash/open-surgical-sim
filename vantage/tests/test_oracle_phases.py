"""Phase-transition logic of the scripted oracles, driven by scripted synthetic observations (no physics).

Each oracle is called with a stub environment whose simulator readings (block pose and speed, jaw angles, contacts) are plain attributes the test
sets before every call. What is tested: the phase order, that each guard condition of a transition blocks it when violated and allows it at its
documented value, that retries and timeouts are bounded, that non-finite readings never trigger a transition, and that the jaw command is
never 'open' before the release phase. What is not tested here (needs physics or kinematics): the geometry of the targets the oracles compute,
the lean planning of BiPeg (swept-hull GJK through the arm's IK), the carry-plan search of NeedlePickCentre and the stage scripts of the
needle-rings and GrapePeel oracles beyond their shared sequencing helpers.
"""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from vantage.oracles import bipeg_transfer_gentle as bp
from vantage.oracles import peg_transfer_gentle as pg
from vantage.oracles import pick_and_place_gentle as pp

S = 5.


# ----------------------------------------------------------------------------------------------------------------------------------------
class PegStub:
    """Readings the peg oracle takes from the simulator; set the attributes, then call the oracle."""
    def __init__(self):
        self.goal = np.array([1., .5, .4])
        self.pos = np.array([1., .5, .6]); self.v = 0.; self.w = 0.
        self.q = np.array([0., 0.])
        self.waypoints = [object(), None, None, None, None]
        self.env = SimpleNamespace(SCALING=S, goal=self.goal, _waypoints=self.waypoints, get_oracle_action=lambda obs: np.full(5, .123))
        self.oracle = pg.GentlePegOracle()
        self.oracle.block_state = lambda env: (self.pos.copy(), self.v, self.w)
        self.oracle._jaw_q = lambda env: self.q.copy()
        self.oracle._lean_direction = lambda env: np.array([1., 0.])
        self.obs = {'observation': np.zeros(7)}

    @property
    def seat(self): return self.goal[2] + pg.SEAT_OFFSET * S

    def seat_block(self, dz=0.):
        self.pos = np.array([self.goal[0], self.goal[1], self.seat + dz]); self.v = self.w = 0.

    def call(self):
        return self.oracle(self.env, self.obs)


class PegOracle(unittest.TestCase):
    def setUp(self):
        self.s = PegStub()

    def to_transport(self):
        self.s.waypoints[:] = [None] * 5
        self.s.call()
        self.assertEqual(self.s.oracle.phase, 'transport')

    def to_descend(self):
        self.to_transport()
        self.s.pos = np.array([1., .5, self.s.seat + pg.HOVER_ABOVE * S]); self.s.call()
        self.assertEqual(self.s.oracle.phase, 'descend')

    def to_lean(self):
        self.to_descend(); self.s.seat_block()
        for _ in range(pg.HOLD_STEPS): self.s.call()
        self.assertEqual(self.s.oracle.phase, 'lean')

    def to_release(self, s=None):
        """Lean: the first call records the start position, then the block slides the full lean distance."""
        s = s or self.s
        s.call(); s.pos = s.pos + [pg.LEAN_MAX * S * 1.01, 0, 0]; s.call()
        self.assertEqual(s.oracle.phase, 'release')

    def test_source_delegates_to_the_stock_waypoints_until_they_are_consumed(self):
        for _ in range(5):
            self.assertTrue(np.allclose(self.s.call(), .123)); self.assertEqual(self.s.oracle.phase, 'source')
        self.s.waypoints[0] = None
        self.s.call()
        self.assertEqual(self.s.oracle.phase, 'transport')

    def test_only_the_first_four_waypoints_gate_the_source_phase(self):
        self.s.waypoints[:] = [None, None, None, None, object()]
        self.s.call(); self.assertEqual(self.s.oracle.phase, 'transport')

    def test_transport_needs_xy_and_height_within_tolerance(self):
        self.to_transport(); s = self.s
        hover = s.seat + pg.HOVER_ABOVE * S
        xy_lim, z_lim = pg.XY_TOL * 2 * S, .003 * S
        for pos in ([1. + xy_lim * 1.01, .5, hover], [1., .5 - xy_lim * 1.01, hover], [1., .5, hover + z_lim * 1.01], [1., .5, hover - z_lim * 1.01]):
            s.pos = np.array(pos); s.call(); self.assertEqual(s.oracle.phase, 'transport', pos)
        s.pos = np.array([1. + xy_lim * .99, .5, hover + z_lim * .99]); s.call()
        self.assertEqual(s.oracle.phase, 'descend')

    def test_transport_and_descend_commands_keep_the_jaws_closed(self):
        self.to_transport(); self.assertEqual(self.s.call()[4], -.5)
        self.to_descend; self.s.pos = np.array([1., .5, self.s.seat + pg.HOVER_ABOVE * S]); self.s.call()
        self.assertEqual(self.s.call()[4], -.5)

    def test_descend_to_lean_needs_hold_steps_consecutive_seated_readings(self):
        self.to_descend(); s = self.s
        s.seat_block(); s.call()
        self.assertEqual(s.oracle.phase, 'descend')                       # one seated reading is not enough
        s.pos[2] += 1.; s.call(); s.seat_block(); s.call()                # a break resets the count
        self.assertEqual(s.oracle.phase, 'descend')
        s.call()
        self.assertEqual(s.oracle.phase, 'lean')
        self.assertEqual(set(s.oracle.release_info), {'xy_err', 'height_above_seated', 'speed', 'ang_speed'})

    def test_each_seated_condition_blocks_the_descend_exit(self):
        for name, change in (('xy', lambda s: s.pos.__setitem__(0, s.goal[0] + pg.XY_TOL * S * 1.01)),
                             ('z', lambda s: s.pos.__setitem__(2, s.seat + pg.STALL_Z_TOL * S * 1.05)),
                             ('v', lambda s: setattr(s, 'v', pg.V_TOL * S * 1.01)),
                             ('w', lambda s: setattr(s, 'w', pg.W_TOL * 1.01))):
            s = PegStub(); s.waypoints[:] = [None] * 5; s.call()
            s.pos = np.array([1., .5, s.seat + pg.HOVER_ABOVE * S]); s.call()
            s.seat_block(); change(s)
            for _ in range(6): s.call()
            self.assertEqual(s.oracle.phase, 'descend', name)

    def test_nan_readings_never_seat_the_block(self):
        self.to_descend(); s = self.s
        s.pos = np.array([np.nan, np.nan, np.nan])
        for _ in range(20): s.call()
        self.assertEqual(s.oracle.phase, 'descend')

    def test_a_block_resting_on_the_board_just_above_seat_is_accepted_after_a_stalled_descent(self):
        self.to_descend(); s = self.s
        s.seat_block(dz=.0012 * S)                                       # above Z_TOL (not seated), within STALL_Z_TOL
        for _ in range(pg.STALL_STEPS + 1 + pg.HOLD_STEPS + 1): s.call()
        self.assertEqual(s.oracle.phase, 'lean')

    def test_descend_has_no_timeout_of_its_own(self):
        self.to_descend(); s = self.s
        s.pos = np.array([1., .5, s.seat + .05 * S])                      # hovering, never descends
        for _ in range(300): s.call()
        self.assertEqual(s.oracle.phase, 'descend')                       # bounded only by the environment's step budget

    def test_lean_ends_on_distance_stall_or_step_limit(self):
        # distance reached
        self.to_lean(); s = self.s; self.to_release()
        self.assertFalse(s.oracle.lean_info['stalled_on_peg'])
        # no progress: ends at the step limit, not before
        s = PegStub(); s.waypoints[:] = [None] * 5; s.call(); s.pos = np.array([1., .5, s.seat + pg.HOVER_ABOVE * S]); s.call(); s.seat_block()
        for _ in range(pg.HOLD_STEPS): s.call()
        for i in range(pg.LEAN_MAX_STEPS):
            s.call(); self.assertEqual(s.oracle.phase, 'lean', i)
        s.call(); self.assertEqual(s.oracle.phase, 'release')
        # progress that stops after .5 mm: stalled on the peg
        s = PegStub(); s.waypoints[:] = [None] * 5; s.call(); s.pos = np.array([1., .5, s.seat + pg.HOVER_ABOVE * S]); s.call(); s.seat_block()
        for _ in range(pg.HOLD_STEPS): s.call()
        x0 = s.pos[0]
        for dx in (0., .0006 * S, .0006 * S, .0006 * S):
            s.pos[0] = x0 + dx; s.call()
        self.assertEqual(s.oracle.phase, 'release'); self.assertTrue(s.oracle.lean_info['stalled_on_peg'])

    def test_lean_keeps_the_jaws_closed_and_release_opens_them(self):
        self.to_lean(); s = self.s
        self.assertEqual(s.call()[4], -.5)
        s.pos = s.pos + [pg.LEAN_MAX * S * 1.01, 0, 0]; a = s.call()
        self.assertEqual(s.oracle.phase, 'release'); self.assertEqual(a[4], -.5)       # the transition step itself is still closed
        self.assertEqual(s.call()[4], .5)

    def test_release_waits_for_open_and_settled_jaws_but_has_a_step_limit(self):
        self.to_lean(); s = self.s; self.to_release()
        s.q = np.array([.1, .1])                                          # never opens
        for i in range(pg.OPEN_MAX_STEPS - 1):
            s.call(); self.assertEqual(s.oracle.phase, 'release', i)
        s.call(); self.assertEqual(s.oracle.phase, 'retreat')
        # open and settled: leaves after OPEN_MIN_STEPS, not on the first reading (needs a previous reading to judge settling)
        self.s = PegStub(); self.to_lean(); s = self.s; self.to_release()
        s.q = np.array([.34, .34])
        s.call(); self.assertEqual(s.oracle.phase, 'release')
        s.call(); self.assertEqual(s.oracle.phase, 'retreat')
        # open but still moving
        self.s = PegStub(); self.to_lean(); s = self.s; self.to_release()
        for i in range(pg.OPEN_MAX_STEPS - 1):
            s.q = np.array([.33 + .004 * (i % 2) * 2, .34]); s.call()
        self.assertEqual(s.oracle.phase, 'release')

    def test_retreat_rises_for_retreat_steps_then_holds_still_with_open_jaws(self):
        self.to_lean(); s = self.s; self.to_release()
        s.q = np.array([.34, .34]); s.call(); s.call()
        self.assertEqual(s.oracle.phase, 'retreat'); self.assertTrue(s.oracle.release_commanded())
        ups = [s.call() for _ in range(pg.RETREAT_STEPS)]
        self.assertTrue(all(a[2] == pg.RETREAT_SPEED and a[4] == .5 for a in ups))
        after = [s.call() for _ in range(5)]
        self.assertTrue(all(np.allclose(a[:4], 0) and a[4] == .5 for a in after))
        self.assertEqual(s.oracle.retreat_steps, pg.RETREAT_STEPS + 5)

    def test_phase_order_and_the_jaw_never_opens_before_release(self):
        s = self.s; seen = []; opened_in = set()
        def step():
            a = s.call(); seen.append(s.oracle.phase)
            if a[4] > 0: opened_in.add(seen[-1])
        s.waypoints[:] = [None] * 5; step()
        s.pos = np.array([1., .5, s.seat + pg.HOVER_ABOVE * S]); step()
        s.seat_block()
        for _ in range(3): step()
        s.pos = s.pos + [pg.LEAN_MAX * S * 1.01, 0, 0]; step()
        s.q = np.array([.34, .34])
        for _ in range(3): step()
        order = [p for i, p in enumerate(seen) if i == 0 or seen[i - 1] != p]
        self.assertEqual(order, ['transport', 'descend', 'lean', 'release', 'retreat'])
        self.assertTrue(opened_in <= {'release', 'retreat'})


# ----------------------------------------------------------------------------------------------------------------------------------------
class PickPlaceStub:
    def __init__(self):
        self.goal = np.array([.6, .1, .3, .6, -.1, .3])
        self.bottom = [.5, .5]; self.touch = [False, False]; self.jaw_touch = [False, False]
        self.geo = SimpleNamespace(bottom=lambda env, k: self.bottom[k], touching=lambda env, k: self.touch[k],
                                   jaw_touching=lambda env, k: self.jaw_touch[k])
        self.oracle = pp.GentlePickAndPlaceOracle(); self.oracle.geo = self.geo; self.oracle.plate_top = [.3, .3]
        self.env = object()
        self.pt = [np.array([.4, .1, .2]), np.array([.4, -.1, .2])]
        self.eef = np.array([.4, .1, .5]); self.yaw = 0.; self.jaw = .5
        self.obj_z = [.2, .2]

    def obs(self):
        o = np.zeros(31)
        o[:3] = self.eef; o[5] = self.yaw; o[6] = self.jaw
        for k in range(2):
            o[7 + 3 * k:10 + 3 * k] = [self.pt[k][0], self.pt[k][1], self.obj_z[k]]
            o[19 + 3 * k:22 + 3 * k] = self.pt[k]
            o[27 + 3 * k] = 0.
        return {'observation': o, 'desired_goal': self.goal}

    def call(self):
        return self.oracle(self.env, self.obs())


class PickPlaceOracle(unittest.TestCase):
    def setUp(self):
        self.s = PickPlaceStub()

    def hover(self): return np.r_[self.s.pt[0][:2], self.s.pt[0][2] + pp.HOVER_DZ + .1]

    def to_descend(self):
        s = self.s; s.eef = self.hover(); s.call(); self.assertEqual(s.oracle.phase, 'descend')

    def to_close(self):
        self.to_descend(); s = self.s
        s.eef = np.r_[s.pt[0][:2], s.pt[0][2] + pp.GRASP_DZ]; s.call(); self.assertEqual(s.oracle.phase, 'close')

    def to_lift(self):
        self.to_close(); s = self.s
        for j in (.5, .1, .1): s.jaw = j; s.call()
        self.assertEqual(s.oracle.phase, 'lift')

    def test_approach_needs_xy_height_and_yaw_all_within_tolerance(self):
        s = self.s; h = self.hover()
        for eef, yaw in ((h + [.0051, 0, 0], 0.), (h + [0, -.0051, 0], 0.), (h + [0, 0, .0101], 0.), (h, .031)):
            s.eef = eef; s.yaw = yaw; s.call(); self.assertEqual(s.oracle.phase, 'approach', (eef, yaw))
        s.eef = h + [.0049, 0, .0099]; s.yaw = 0.; s.call(); self.assertEqual(s.oracle.phase, 'descend')

    def test_descend_to_close_on_reaching_or_on_a_stalled_descent_near_the_target(self):
        self.to_descend(); s = self.s
        tgt = np.r_[s.pt[0][:2], s.pt[0][2] + pp.GRASP_DZ]
        s.eef = tgt + [.0041, 0, 0]; s.call(); self.assertEqual(s.oracle.phase, 'descend')
        s.eef = tgt + [0, 0, .0041]; s.call(); self.assertEqual(s.oracle.phase, 'descend')     # high and not stalled yet
        s.eef = tgt + [0, 0, .02]                                                              # stalled 2 cm above (workspace floor)
        for _ in range(6): s.call()
        self.assertEqual(s.oracle.phase, 'close')

    def test_stall_far_from_the_target_does_not_count(self):
        self.to_descend(); s = self.s
        s.eef = np.r_[s.pt[0][:2], s.pt[0][2] + pp.GRASP_DZ + .05]
        for _ in range(12): s.call()
        self.assertEqual(s.oracle.phase, 'descend')

    def test_close_waits_for_the_jaw_angle_to_settle(self):
        self.to_close(); s = self.s
        for j in (.5, .3, .1, .02):                                      # still closing: consecutive differences >= JAW_TOL
            s.jaw = j; a = s.call(); self.assertEqual(a[4], -.5)
        self.assertEqual(s.oracle.phase, 'close')
        s.jaw = .02; s.call(); self.assertEqual(s.oracle.phase, 'lift')

    def test_close_needs_at_least_close_min_samples(self):
        self.to_close(); s = self.s
        s.jaw = .1; s.call(); s.jaw = .1; s.call()
        self.assertEqual(s.oracle.phase, 'close')
        s.jaw = .1; s.call(); self.assertEqual(s.oracle.phase, 'lift')

    def test_lift_to_transport_when_the_object_rose(self):
        self.to_lift(); s = self.s
        s.obj_z[0] = .2; s.pt[0] = np.array([.4, .1, .2 + .059]); s.call(); self.assertEqual(s.oracle.phase, 'lift')
        s.pt[0] = np.array([.4, .1, .2 + .061]); s.call(); self.assertEqual(s.oracle.phase, 'transport')

    def test_empty_grasp_retries_at_most_twice_then_keeps_lifting(self):
        s = self.s
        self.to_lift()
        for attempt in range(3):
            s.call()                                                      # records the tool height at the start of the lift
            s.eef = s.eef + [0, 0, .07]                                   # tool rose, object did not
            s.call()
            if attempt < 2:
                self.assertEqual(s.oracle.phase, 'approach', attempt); self.assertEqual(s.oracle.retries, attempt + 1)
                s.eef = self.hover(); s.call()                            # approach -> descend
                s.eef = np.r_[s.pt[0][:2], s.pt[0][2] + pp.GRASP_DZ]; s.call()
                s.jaw_hist = []
                for j in (.5, .1, .1): s.jaw = j; s.call()
                self.assertEqual(s.oracle.phase, 'lift')
            else:
                self.assertEqual(s.oracle.phase, 'lift'); self.assertEqual(s.oracle.retries, 2)

    def to_transport(self):
        self.to_lift(); s = self.s; s.pt[0] = np.array([.4, .1, .27]); s.call(); self.assertEqual(s.oracle.phase, 'transport')

    def test_transport_to_lower_needs_xy_and_height_of_the_object_over_the_goal(self):
        self.to_transport(); s = self.s; g = s.goal[:3]
        for p in (g + [.0101, 0, pp.CLEAR_DZ], g + [0, 0, pp.CLEAR_DZ + .0201], g + [0, 0, pp.CLEAR_DZ - .0201]):
            s.pt[0] = np.array(p); s.call(); self.assertEqual(s.oracle.phase, 'transport')
        s.pt[0] = g + [.0099, 0, pp.CLEAR_DZ + .0199]; s.call(); self.assertEqual(s.oracle.phase, 'lower')

    def to_lower(self):
        self.to_transport(); s = self.s; s.pt[0] = s.goal[:3] + [0, 0, pp.CLEAR_DZ]; s.call(); self.assertEqual(s.oracle.phase, 'lower')

    def test_lower_ends_on_plate_contact_or_the_touch_height_only(self):
        self.to_lower(); s = self.s
        s.bottom[0] = .3 + pp.TOUCH_H + 1e-6; s.touch[0] = False; a = s.call()
        self.assertEqual(s.oracle.phase, 'lower'); self.assertEqual(a[4], -.5); self.assertLess(a[2], 0)
        s.bottom[0] = .3 + pp.TOUCH_H - 1e-6; s.call(); self.assertEqual(s.oracle.phase, 'settle')

    def test_lower_on_contact_even_when_still_high(self):
        self.to_lower(); s = self.s
        s.bottom[0] = .35; s.touch[0] = True; s.call(); self.assertEqual(s.oracle.phase, 'settle')
        self.assertTrue(s.oracle.contact_info['touching'])

    def test_settle_then_release_keeps_closed_for_one_step_then_opens(self):
        self.to_lower(); s = self.s
        s.touch[0] = True; s.call()
        a = s.call(); self.assertEqual(s.oracle.phase, 'release'); self.assertEqual(a[4], -.5)
        s.jaw_touch[0] = True; a = s.call(); self.assertEqual(a[4], .5); self.assertEqual(s.oracle.phase, 'release')

    def test_release_ends_only_after_a_second_reading_with_no_jaw_contact(self):
        self.to_lower(); s = self.s; s.touch[0] = True; s.call(); s.call()
        s.jaw_touch[0] = False; s.call()                                 # first reading never counts (needs history)
        self.assertEqual(s.oracle.phase, 'release')
        s.jaw_touch[0] = True; s.call(); self.assertEqual(s.oracle.phase, 'release')
        s.jaw_touch[0] = False; s.call(); self.assertEqual(s.oracle.phase, 'retreat')
        self.assertIn('steps_to_clear', s.oracle.release_info)

    def test_release_has_no_timeout_while_the_jaws_keep_touching(self):
        self.to_lower(); s = self.s; s.touch[0] = True; s.call(); s.call(); s.jaw_touch[0] = True
        for _ in range(200): s.call()
        self.assertEqual(s.oracle.phase, 'release')

    def test_retreat_to_the_next_object_and_finally_done(self):
        self.to_lower(); s = self.s; s.touch[0] = True; s.call(); s.call(); s.call(); s.call()
        self.assertEqual(s.oracle.phase, 'retreat')
        s.eef = np.r_[.4, .1, .3 + pp.RETREAT_CLEAR - .001]; a = s.call()
        self.assertEqual(s.oracle.phase, 'retreat'); self.assertGreater(a[2], 0); self.assertEqual(a[4], .5)
        s.eef = np.r_[.4, .1, .3 + pp.RETREAT_CLEAR + .001]; s.call()
        self.assertEqual((s.oracle.k, s.oracle.phase, s.oracle.retries), (1, 'approach', 0))
        self.assertEqual(len(s.oracle.rel_log), 1)
        # second object: skip straight to retreat
        s.oracle.phase = 'retreat'; s.oracle.contact_info = {}; s.oracle.release_info = {}
        s.eef = np.r_[.4, -.1, .3 + pp.RETREAT_CLEAR + .001]; s.call()
        self.assertEqual((s.oracle.k, s.oracle.phase), (2, 'done'))
        for _ in range(5):
            a = s.call(); self.assertTrue(np.allclose(a[:4], 0) and a[4] == .5)
        self.assertEqual(s.oracle.phase, 'done')

    def test_yaw_target_is_latched_at_approach_and_not_rechosen_during_descent(self):
        self.to_descend(); s = self.s
        self.assertEqual(s.oracle.yaw_t, 0.)
        o = s.obs(); o['observation'][27] = 1.0                           # the object's yaw reading changes mid-descent
        s.oracle(s.env, o)
        self.assertEqual(s.oracle.yaw_t, 0.)


# ----------------------------------------------------------------------------------------------------------------------------------------
class BiPegStub:
    def __init__(self):
        self.goal = np.array([1., .5, .4])
        self.pos = np.array([1., .5, .9]); self.v = self.w = 0.
        self.n_touch = 0; self.jj = {0: 0., 1: 0.}; self.touch_n = {0: 0, 1: 0}
        wp5 = np.r_[[.3, .1, .6], 0.2, .5, [.3, -.1, .6], -.2, .5]
        self.waypoints = [None] * 6; self.waypoints[5] = wp5
        self.done = [False] * 5
        self.env = SimpleNamespace(SCALING=S, goal=self.goal, _waypoints=self.waypoints, _waypoints_done=self.done,
                                   get_oracle_action=lambda obs: np.full(10, .321))
        o = bp.GentleBiPegOracle()
        o.block_state = lambda t: (self.pos.copy(), self.v, self.w)
        o.jaw_joint = lambda t, arm: self.jj[arm]
        o.jaw_contact = lambda t, arm: (self.touch_n[arm], 0.)
        o._aim_second_at_lobe = lambda t, obs: None
        o._lean_plan = lambda t, arm, pos: (np.array([1., 0.]), self.lean_L)
        self.lean_L = .007
        self.oracle = o
        self.eef = np.zeros(14); self.eef[:3] = wp5[:3] + [0, 0, .05]; self.eef[7:10] = wp5[5:8]

    @property
    def seat(self): return self.goal[2] + bp.SEAT_OFFSET * S

    def call(self):
        return self.oracle(self.env, {'observation': self.eef.copy()})


class BiPegOracle(unittest.TestCase):
    def setUp(self):
        self.s = BiPegStub()

    def to_phase(self, name):
        s = self.s
        for k in range(5): s.done[k] = True
        order = ['h_descend', 'h_close', 'h_confirm', 'h_open', 'h_clear', 'transport', 'descend', 'lean', 'release', 'retreat', 'done']
        s.call()
        for target in order[:order.index(name) + 1]:
            if s.oracle.phase == name: return
            self.advance_from(s.oracle.phase)
        self.assertEqual(s.oracle.phase, name)

    def advance_from(self, ph):
        s = self.s; o = s.oracle
        if ph == 'h_descend': s.eef[:3] = o.B_hold; s.call()
        elif ph == 'h_close': s.call(); s.call()
        elif ph == 'h_confirm':
            s.touch_n[0] = 2; s.jj[0] = -.2
            for _ in range(bp.CONFIRM_STEPS + 1): s.call()
        elif ph == 'h_open':
            s.touch_n[1] = 0
            for _ in range(10):
                s.jj[1] = -(o._ramp['cmd'] if o._ramp else 0.) * bp.JOINT_PER_CMD
                s.call()
                if o.phase != 'h_open': break
        elif ph == 'h_clear':
            s.eef[9] = s.oracle.A_hold[2] + .08; s.eef[8] = bp.HOME_Y_FIRST
            for _ in range(10):
                s.call()
                if o.phase != 'h_clear': break
        elif ph == 'transport':
            s.pos = np.r_[s.goal[:2], s.goal[2] + bp.CARRY_ABOVE]; s.call()
        elif ph == 'descend':
            s.pos = np.r_[s.goal[:2], s.seat]; s.v = s.w = 0.
            for _ in range(bp.HOLD_STEPS): s.call()
        elif ph == 'lean':
            s.lean_L = 0.; s.call()
        elif ph == 'release':
            s.touch_n[0] = 0
            for _ in range(10):
                s.jj[0] = -(o._ramp['cmd'] if o._ramp else 0.) * bp.JOINT_PER_CMD
                s.call()
                if o.phase != 'release': break
        elif ph == 'retreat':
            s.call(); s.eef[2] += bp.RETREAT_UP + .01; s.call(); s.eef[1] += bp.RETREAT_SIDE + .01; s.call()

    def test_source_delegates_until_the_fifth_waypoint_is_done(self):
        s = self.s
        for k in range(4):
            s.done[k] = True
            self.assertTrue(np.allclose(s.call(), .321)); self.assertEqual(s.oracle.phase, 'source')
        s.done[4] = True; s.call()
        self.assertEqual(s.oracle.phase, 'h_descend')

    def test_full_phase_order(self):
        s = self.s; seen = []
        for k in range(5): s.done[k] = True
        s.call()
        for _ in range(60):
            seen.append(s.oracle.phase)
            if s.oracle.phase == 'done': break
            self.advance_from(s.oracle.phase)
        order = [p for i, p in enumerate(seen) if i == 0 or seen[i - 1] != p]
        self.assertEqual(order, ['h_descend', 'h_close', 'h_confirm', 'h_open', 'h_clear', 'transport', 'descend', 'lean', 'release', 'retreat', 'done'])

    def test_second_arm_must_reach_the_lobe_before_closing(self):
        s = self.s
        for k in range(5): s.done[k] = True
        s.call(); hold = s.oracle.B_hold.copy()
        s.eef[:3] = hold + [.0041, 0, 0]; s.call(); s.call(); self.assertEqual(s.oracle.phase, 'h_descend')
        s.eef[:3] = hold + [.0039, 0, 0]; s.call(); self.assertEqual(s.oracle.phase, 'h_close')

    def test_confirm_gate_needs_both_jaws_steady_and_held_open_for_consecutive_steps(self):
        self.to_phase('h_confirm'); s = self.s
        def feed(n, jj, drift=0.):
            s.touch_n[0] = n
            s.jj[0] = jj; s.call()
        feed(1, -.2); feed(1, -.2); feed(1, -.2)                         # one jaw only: never confirms
        self.assertEqual(s.oracle.phase, 'h_confirm')
        feed(2, -.2); feed(2, -.2)                                       # steady, two jaws, held open: counts 1 (first reading has no history) ...
        feed(2, -.2)
        self.assertEqual(s.oracle.phase, 'h_open'); self.assertTrue(s.oracle.handover_info['confirmed'])

    def test_confirm_resets_on_any_miss_and_rejects_a_shut_or_moving_jaw(self):
        for bad in ({'n': 1}, {'jj': -bp.HELD_JOINT_MIN + 1e-4}, {'jj': 0.}, {'drift': .0045}):
            s = BiPegStub(); self.s = s; self.to_phase('h_confirm')
            for i in range(8):
                n = bad.get('n', 2); jj = bad.get('jj', -.2) - (bad.get('drift', 0.) * i)
                s.touch_n[0] = n; s.jj[0] = jj; s.call()
            self.assertEqual(s.oracle.phase, 'h_confirm', bad)

    def test_confirm_times_out_into_abort_and_nothing_is_released(self):
        self.to_phase('h_confirm'); s = self.s
        a_cmds = []
        for _ in range(bp.CONFIRM_MAX + 2):
            a = s.call(); a_cmds.append(a[9])
            if s.oracle.phase == 'abort': break
        self.assertEqual(s.oracle.phase, 'abort')
        self.assertFalse(s.oracle.handover_info['confirmed'])
        for _ in range(30):
            a = s.call(); a_cmds.append(a[9]); self.assertEqual(s.oracle.phase, 'abort')
        self.assertTrue(all(c <= 0 for c in a_cmds), 'the first arm must never be told to open after a failed gate')

    def test_first_arm_jaw_command_is_closed_through_every_phase_before_h_open(self):
        s = self.s
        for k in range(5): s.done[k] = True
        cmds = []
        for _ in range(40):
            ph = s.oracle.phase
            a = s.call()
            if ph in ('h_descend', 'h_close', 'h_confirm'): cmds.append(a[9])
            if ph == 'h_open': break
            self.advance_from(s.oracle.phase) if ph != 'source' else None
        self.assertTrue(cmds and all(c == -.5 for c in cmds))

    def test_open_ramp_widens_until_quiet_and_tracking_then_keeps_the_found_opening(self):
        self.to_phase('h_open'); s = self.s; o = s.oracle
        s.jj[1] = -.3                                                     # holding angle
        a = s.call(); first = a[9]
        self.assertAlmostEqual(first, min(.5, .3 / bp.JOINT_PER_CMD))
        s.touch_n[1] = 1                                                  # still touching: widen each step
        a2 = s.call(); a3 = s.call()
        self.assertAlmostEqual(a2[9], first + bp.OPEN_STEP); self.assertAlmostEqual(a3[9], first + 2 * bp.OPEN_STEP)
        self.assertEqual(o.phase, 'h_open')
        s.touch_n[1] = 0; s.jj[1] = -a3[9] * bp.JOINT_PER_CMD
        s.call(); self.assertEqual(o.phase, 'h_open')                    # one quiet step is not enough
        s.jj[1] = -s.call()[9] * bp.JOINT_PER_CMD
        for _ in range(3):
            if o.phase != 'h_open': break
            s.jj[1] = -o._ramp['cmd'] * bp.JOINT_PER_CMD; s.call()
        self.assertEqual(o.phase, 'h_clear'); self.assertTrue(o.handover_info['open_converged'])
        self.assertAlmostEqual(o.open_cmd[1], o.handover_info['first_open_cmd'])

    def test_open_ramp_falls_back_to_fully_open_after_open_max_steps(self):
        self.to_phase('h_open'); s = self.s; o = s.oracle
        s.jj[1] = -.3; s.touch_n[1] = 1
        for _ in range(bp.OPEN_MAX + 3):
            s.call()
            if o.phase != 'h_open': break
        self.assertEqual(o.phase, 'h_clear'); self.assertFalse(o.handover_info['open_converged']); self.assertEqual(o.open_cmd[1], .5)

    def test_first_arm_jaw_stays_at_the_found_opening_afterwards(self):
        self.to_phase('transport'); s = self.s
        self.assertTrue(all(np.isclose(s.call()[9], s.oracle.open_cmd[1]) for _ in range(3)))

    def test_transport_to_descend_needs_xy_and_carry_height(self):
        self.to_phase('transport'); s = self.s; g = s.goal
        for p in (g + [.0151, 0, bp.CARRY_ABOVE], g + [0, 0, bp.CARRY_ABOVE + .0151], g + [0, -.0151, bp.CARRY_ABOVE]):
            s.pos = np.array(p); s.call(); self.assertEqual(s.oracle.phase, 'transport')
        s.pos = g + [.0149, 0, bp.CARRY_ABOVE]; s.call(); self.assertEqual(s.oracle.phase, 'descend')

    def test_descend_needs_hold_steps_seated_and_each_seated_condition(self):
        self.to_phase('descend'); s = self.s
        s.pos = np.r_[s.goal[:2], s.seat]; s.call(); self.assertEqual(s.oracle.phase, 'descend')
        s.v = bp.V_TOL * S * 1.01; s.call(); s.call(); s.call(); self.assertEqual(s.oracle.phase, 'descend')
        s.v = 0.; s.w = bp.W_TOL * 1.01; s.call(); s.call(); self.assertEqual(s.oracle.phase, 'descend')
        s.w = 0.; s.pos = np.r_[s.goal[:2] + [bp.XY_TOL * S * 1.01, 0], s.seat]; s.call(); s.call(); self.assertEqual(s.oracle.phase, 'descend')
        s.pos = np.r_[s.goal[:2], s.seat + bp.Z_TOL * S * 1.01]; s.call(); s.call(); self.assertEqual(s.oracle.phase, 'descend')
        s.pos = np.r_[s.goal[:2], s.seat]; s.call(); s.call(); self.assertEqual(s.oracle.phase, 'lean')

    def test_nan_block_state_never_seats(self):
        self.to_phase('descend'); s = self.s; s.pos = np.full(3, np.nan)
        for _ in range(30): s.call()
        self.assertEqual(s.oracle.phase, 'descend')

    def test_lean_ends_on_zero_plan_distance_stall_or_step_limit(self):
        self.to_phase('lean'); s = self.s
        self.assertEqual(s.oracle.phase, 'lean')
        # to_phase('lean') consumed nothing of the lean itself; no progress, planned 7 mm: ends at the step limit
        s.lean_L = .007
        for i in range(bp.LEAN_MAX_STEPS):
            s.call(); self.assertEqual(s.oracle.phase, 'lean', i)
        s.call(); self.assertEqual(s.oracle.phase, 'release')

    def test_lean_distance_reached_and_stall_on_wall(self):
        self.to_phase('lean'); s = self.s; s.lean_L = .007
        s.call(); s.pos = s.pos + [.0071, 0, 0]; s.call()
        self.assertEqual(s.oracle.phase, 'release'); self.assertFalse(s.oracle.lean_info['stalled_on_wall'])
        s = BiPegStub(); self.s = s; self.to_phase('lean'); s.lean_L = .007
        s.call(); x0 = s.pos[0]
        for dx in (.0, .0015, .00151, .00152):
            s.pos[0] = x0 + dx; s.call()
        self.assertEqual(s.oracle.phase, 'release'); self.assertTrue(s.oracle.lean_info['stalled_on_wall'])

    def test_retreat_rises_then_withdraws_then_holds_still(self):
        self.to_phase('retreat'); s = self.s; o = s.oracle
        a = s.call(); self.assertGreater(a[2], 0); self.assertEqual(o.phase, 'retreat')      # rising first
        s.eef[2] += bp.RETREAT_UP + .001
        a = s.call(); self.assertEqual(a[2], 0); self.assertGreater(a[1], 0); self.assertEqual(o.phase, 'retreat')   # then +y
        s.eef[1] += bp.RETREAT_SIDE - .001; s.call(); self.assertEqual(o.phase, 'retreat')
        s.eef[1] += .002; s.call(); self.assertEqual(o.phase, 'done')
        self.assertTrue(np.allclose(s.call()[:3], 0)); self.assertEqual(s.call()[4], o.open_cmd[0])

    def test_retreat_withdrawal_ends_on_its_own_step_limit_but_the_rise_has_none(self):
        self.to_phase('retreat'); s = self.s; o = s.oracle
        for _ in range(100): s.call()                                  # never rises: stays in the rising stage
        self.assertEqual(o.phase, 'retreat')
        s.eef[2] += bp.RETREAT_UP + .001
        for _ in range(bp.LEAN_MAX_STEPS * 5): s.call()                # risen but never moved sideways: the 40-step limit ends it
        self.assertEqual(o.phase, 'done')


# ----------------------------------------------------------------------------------------------------------------------------------------
class RegraspSequencer(unittest.TestCase):
    """NeedleRegraspBluntTipUp.get_oracle_action: waypoints are pursued strictly in order; waypoint 3 (tool 1 may open) is gated on tool 2's jaws."""
    def make(self):
        from vantage.tasks.needle_regrasp_blunt_tipup import NeedleRegraspBluntTipUp
        wps = [np.r_[[i * .1, 0, 3.], 0., .8 if i < 3 else -.8, [i * .1, .5, 3.], 0., -.8] for i in range(5)]
        env = SimpleNamespace(_waypoints=wps, _locks=[None] * 5, _targets=[None] * 5, _wp_done=[False] * 5, SCALING=S, tool2_jaws=[True, True],
                              jaw_contacts=lambda arm: env.tool2_jaws if arm == 1 else [False, False], pair=SimpleNamespace(locked_angles=[None, None]))
        env.act = lambda obs: NeedleRegraspBluntTipUp.get_oracle_action(env, obs)
        return env

    def obs_at(self, wp):
        o = np.zeros(14); o[0:3] = wp[0:3]; o[7:10] = wp[5:8]; o[4] = wp[3]; o[11] = wp[8]
        return {'observation': o}

    def test_pursues_the_first_unfinished_waypoint_only(self):
        e = self.make(); far = {'observation': np.zeros(14)}
        a = e.act(far)
        self.assertEqual(a[4], e._waypoints[0][4]); self.assertEqual(e._wp_done, [False] * 5)

    def test_waypoints_complete_in_order_and_the_default_action_follows(self):
        e = self.make()
        for i in range(5):
            if i == 3: e.tool2_jaws = [True, True]
            e.act(self.obs_at(e._waypoints[i]))
            self.assertEqual(e._wp_done, [True] * (i + 1) + [False] * (4 - i), i)
        a = e.act(self.obs_at(e._waypoints[4]))
        self.assertTrue(np.allclose(a, [0, 0, 0, 0, .8, 0, 0, 0, 0, -.8]))

    def test_a_later_waypoint_is_not_marked_while_an_earlier_one_is_unreached(self):
        e = self.make(); e.act(self.obs_at(e._waypoints[2]))
        self.assertEqual(e._wp_done, [False] * 5)

    def test_tool_one_opens_only_when_both_jaws_of_tool_two_touch(self):
        e = self.make()
        for i in range(3): e.act(self.obs_at(e._waypoints[i]))
        e.tool2_jaws = [True, False]
        for _ in range(5): e.act(self.obs_at(e._waypoints[3]))
        self.assertFalse(e._wp_done[3])
        e.tool2_jaws = [True, True]; e.act(self.obs_at(e._waypoints[3]))
        self.assertTrue(e._wp_done[3])

    def test_both_arms_must_reach_the_waypoint(self):
        e = self.make(); o = self.obs_at(e._waypoints[0]); o['observation'][7] += .05
        e.act(o); self.assertFalse(e._wp_done[0])


# ----------------------------------------------------------------------------------------------------------------------------------------
class NeedlePickOracle(unittest.TestCase):
    """CentreOracle phases above -> descend -> close -> lift -> carry on a FLAT needle, with the wrist-plan search bypassed (flavor and carry preset)."""
    def setUp(self):
        from vantage.oracles import needle_pick_centre as nc
        from vantage.tasks import needle_pick_centre as T
        self.nc, self.T = nc, T
        self.needle = SimpleNamespace(Rn=Rotation.identity(), C=np.array([2.8, 0., .3]), com=np.array([2.8, 0., .3]))
        self.pose = np.r_[[2.8, 0., 3.6], 0., 0., 0., 1.]
        self.env = SimpleNamespace(SCALING=S, pad_top=.3, goal=np.array([2.8, 0., 3.9]), bearing=np.array([1., 0., 0.]), _activated=-1,
                                   _contact_constraint=None, rot_goal=None, needle_state=lambda: self.needle,
                                   robot=SimpleNamespace(link_pose=lambda name: self.pose.copy()))
        self.o = nc.CentreOracle(self.env)
        self.o.flavor = dict(rel=np.eye(3), s1=1., s2=1., psi=0.)
        self.replans = []
        self.o._replan_carry = lambda n, Gn, Rc, eef: (self.replans.append(1), setattr(self.o, 'carry', dict(dirn=1, psi=0., sign=1., tilt=0., tilt_az=0.)))
        G, Gn, er = self.o._grasp(self.needle); self.G = G
        g = self.o._eef_for(G, np.eye(3)).copy(); g[2] = .3 + nc.TIP_CLEARANCE + nc.JAW_LEN
        self.grasp = g; self.pre = g + [0, 0, nc.STANDOFF_FLAT]
        self.hold = self.G - np.array([0., nc.JAW_LEN, 0.])          # eef whose jaw-tip centre sits on the grasp point (the stub's jaw axis is y)

    def act(self, eef=None, quat=None):
        if eef is not None: self.pose[:3] = eef
        if quat is not None: self.pose[3:] = quat
        return self.o.act({})

    def test_a_flat_needle_starts_above_and_an_arched_one_orients_first(self):
        self.assertEqual((self.o.kind, self.o.phase), ('flat', 'above'))
        self.needle.Rn = Rotation.from_euler('x', 90, degrees=True)
        o2 = self.nc.CentreOracle(self.env); self.assertEqual((o2.kind, o2.phase), ('arched', 'orient'))

    def test_above_to_descend_needs_position_and_orientation(self):
        self.act(self.pre + [.0041, 0, 0]); self.assertEqual(self.o.phase, 'above')
        self.act(self.pre, Rotation.from_euler('z', 3.5, degrees=True).as_quat()); self.assertEqual(self.o.phase, 'above')
        self.act(self.pre + [.0039, 0, 0], [0, 0, 0, 1.]); self.assertEqual(self.o.phase, 'descend')

    def test_descend_to_close_on_reaching_and_back_to_above_when_far_off_axis(self):
        self.o.phase = 'descend'
        self.act(self.grasp + [0, 0, .0031]); self.assertEqual(self.o.phase, 'descend')
        self.act(self.grasp + [.013, 0, .02]); self.assertEqual(self.o.phase, 'above')
        self.o.phase = 'descend'; a = self.act(self.grasp + [0, 0, .0029]); self.assertEqual(self.o.phase, 'close'); self.assertEqual(a[4], -.5)

    def to_close(self):
        self.o.phase = 'descend'; self.act(self.grasp + [0, 0, .0029]); self.assertEqual(self.o.phase, 'close')

    def test_close_waits_for_the_weld_and_gives_up_after_six_steps(self):
        self.to_close()
        for i in range(5): self.act(self.grasp); self.assertEqual(self.o.phase, 'close', i)    # steps 2..6, never activated
        self.act(self.grasp); self.assertEqual(self.o.phase, 'above')                         # step 7 > 6: retreat to above

    def test_close_to_lift_needs_activation_and_two_closing_steps(self):
        self.to_close(); self.env._activated = 0
        self.assertEqual(self.o.steps, 1); self.act(self.hold); self.assertEqual(self.o.phase, 'lift')

    def test_lift_commands_rise_with_the_jaws_closed_until_the_weld_and_height_are_there(self):
        self.to_close(); self.env._activated = 0; self.act(self.hold)
        a = self.act(self.hold); self.assertEqual(self.o.phase, 'lift'); self.assertGreater(a[2], 0); self.assertEqual(a[4], -.5)
        self.env._contact_constraint = object()                                                # weld exists, needle still low
        self.act(self.grasp + [0, 0, .05]); self.assertEqual(self.o.phase, 'lift')
        self.needle.C = np.array([2.8, 0., .3 + self.nc.LIFT_G - .001]); G, _, _ = self.o._grasp(self.needle)
        self.act(self.grasp + [0, 0, .05]); self.assertEqual(self.o.phase, 'lift')            # just below the lift height
        self.needle.C = np.array([2.8, 0., .3 + self.nc.LIFT_G + .2])
        self.act(self.grasp + [0, 0, .05]); self.assertEqual(self.o.phase, 'carry'); self.assertEqual(len(self.replans), 1)

    def test_lift_without_the_weld_never_enters_carry(self):
        self.to_close(); self.env._activated = 0; self.act(self.hold)
        self.needle.C = np.array([2.8, 0., 2.]); self.env._contact_constraint = None
        self.act(self.grasp + [0, 0, .05]); self.assertNotEqual(self.o.phase, 'carry')

    def test_needle_that_slips_out_before_the_weld_exists_is_regrasped(self):
        """Regression: with the activation still set but no weld, a needle that fell out of the jaws left the oracle lifting for the rest of the episode."""
        self.to_close(); self.env._activated = 0; self.act(self.hold)
        self.assertEqual(self.o.phase, 'lift'); self.assertIsNone(self.env._contact_constraint)
        self.pose[:3] = self.G + [0., 0., .2]                                                  # the jaws rose, the needle stayed
        a = self.o.act({}); self.assertEqual(self.o.phase, 'above'); self.assertEqual(a[4], .5)    # open: the env releases the stale activation
        self.env._contact_constraint = object(); self.o.phase = 'lift'; self.o.rel = np.eye(3); self.o.lift_R = np.eye(3); self.o.lift_pos = self.grasp.copy()
        self.o.act({}); self.assertEqual(self.o.phase, 'lift')                                 # a held (welded) needle is never counted as lost

    def test_needle_lost_during_lift_or_carry_returns_to_above(self):
        for ph in ('lift', 'carry'):
            o = self.nc.CentreOracle(self.env); o.flavor = self.o.flavor
            o.phase = ph; o.rel = np.eye(3); o.lift_R = np.eye(3); o.prog = 0.; o.prog_rot = Rotation.identity(); o.lift_pos = self.grasp.copy()
            o.carry = dict(dirn=1, psi=0., sign=1., tilt=0., tilt_az=0.)
            self.env._activated = -1
            self.pose[:3] = self.G + [.0, .0, .2]                                               # jaw tip centre far from the grasp point
            o.act({}); self.assertEqual(o.phase, 'above', ph); self.assertIsNone(o.rel)

    def test_the_wrist_orientation_goal_is_always_set_for_the_environment(self):
        self.act(self.pre); self.assertIsNotNone(self.env.rot_goal)

    def test_the_oracle_has_no_attempt_limit_across_above_descend_close_cycles(self):
        for cycle in range(5):                                         # a needle that never gets activated loops forever, one cycle per ~8 actions
            self.o.phase = 'above'
            self.act(self.pre); self.assertEqual(self.o.phase, 'descend')
            self.act(self.grasp + [0, 0, .0029]); self.assertEqual(self.o.phase, 'close')
            for _ in range(6): self.act(self.grasp)
            self.assertEqual(self.o.phase, 'above', cycle)


# ----------------------------------------------------------------------------------------------------------------------------------------
class NeedleRingsSequencer(unittest.TestCase):
    """The shared sequencing of the rings oracle (`_run`): per-target tracking gate, per-target timeout, completion on the last target."""
    def make(self, targets, **kw):
        from vantage.tasks.needle_rings_regrasp_v3 import NeedleRingsRegraspV3Oracle
        o = NeedleRingsRegraspV3Oracle(); o._load(0, targets)
        return o

    def obs(self, p, R=None):
        q = (R or Rotation.identity()).as_quat()
        return {'eef_poses': [np.r_[p, q], np.r_[0., 0., 0., 0., 0., 0., 1.]]}

    def test_advances_only_when_position_and_orientation_are_within_tolerance(self):
        I = Rotation.identity()
        o = self.make([(np.zeros(3), I), (np.ones(3) * .1, I)])
        self.assertFalse(o._run(self.obs([.0041, 0, 0]))); self.assertEqual(o.seq['k'], 0)
        self.assertFalse(o._run(self.obs([0, 0, 0], Rotation.from_euler('z', 5, degrees=True)))); self.assertEqual(o.seq['k'], 0)
        self.assertFalse(o._run(self.obs([.0039, 0, 0], Rotation.from_euler('z', 3.9, degrees=True)))); self.assertEqual(o.seq['k'], 1)

    def test_returns_true_only_on_the_last_target(self):
        I = Rotation.identity(); o = self.make([(np.zeros(3), I), (np.zeros(3), I)])
        self.assertFalse(o._run(self.obs([0, 0, 0]))); self.assertTrue(o._run(self.obs([0, 0, 0])))

    def test_timeout_moves_on_after_the_limit_even_without_tracking(self):
        I = Rotation.identity(); o = self.make([(np.zeros(3), I), (np.zeros(3), I)])
        far = self.obs([1., 0, 0])
        for i in range(10): o._run(far, timeout=10)
        self.assertEqual(o.seq['k'], 0)
        o._run(far, timeout=10); self.assertEqual(o.seq['k'], 1)
        self.assertEqual(o.ph_seq, 0)

    def test_weld_lag_blocks_advancing(self):
        I = Rotation.identity(); o = self.make([(np.zeros(3), I), (np.zeros(3), I)])
        o.rel[1] = {'d0': 0.}; o._grasp_dist_arm = lambda obs, arm: .02
        o._run(self.obs([0, 0, 0]), lag_arm=1); self.assertEqual(o.seq['k'], 0)
        o._grasp_dist_arm = lambda obs, arm: .004
        o._run(self.obs([0, 0, 0]), lag_arm=1); self.assertEqual(o.seq['k'], 1)


# ----------------------------------------------------------------------------------------------------------------------------------------
class GrapeSequencer(unittest.TestCase):
    """GrapePeelOracle.go: reaches the target or gives up after `maxn` actions with a recorded stall (no unbounded loop)."""
    def make(self, tip):
        from vantage.tasks.grape_peel import GrapePeelOracle
        o = GrapePeelOracle.__new__(GrapePeelOracle)
        o.events = []; o.stage = 'approach'; o.stage_actions = {}; o.yaw_target = [None, None]
        o.tip = lambda arm: tip[arm]
        o.env = SimpleNamespace(pair=SimpleNamespace(observation=lambda: np.zeros(14)), attach=[None])
        return o

    def test_returns_true_at_once_when_already_there(self):
        o = self.make([np.zeros(3), np.zeros(3)])
        g = o.go([np.zeros(3), None], [1., -1.])
        with self.assertRaises(StopIteration) as e: next(g)
        self.assertTrue(e.exception.value)

    def test_gives_up_after_maxn_actions_and_records_a_stall(self):
        o = self.make([np.ones(3), np.ones(3)])
        g = o.go([np.zeros(3), None], [1., -1.], maxn=7); n = 0
        try:
            while True: next(g); n += 1
        except StopIteration as e: result = e.value
        self.assertEqual(n, 7); self.assertFalse(result)
        self.assertEqual(o.events[-1][:3], ('stall', 'approach', 7))

    def test_actions_are_limited_to_the_speed_cap_and_carry_the_jaw_command(self):
        o = self.make([np.ones(3), np.ones(3)])
        a = next(o.go([np.array([5., 0, 0]), None], [1., -1.], vmax=.01))
        self.assertAlmostEqual(float(np.linalg.norm(a[:3])), .01 / (.01 * S) , places=6)
        self.assertEqual((a[4], a[9]), (1., -1.))


if __name__ == '__main__':
    unittest.main()

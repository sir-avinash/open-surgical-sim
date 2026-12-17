"""Pure judgement functions of the rigid strict protocol (`vantage.validation.rigid_strict`).

They take per-action and per-tick traces recorded from the simulator and return verdicts; nothing here touches physics, so every threshold
and every branch can be tested with crafted traces (`vantage/tests/test_rule_c.py`).

Rule C: the episode continues after the oracle's release and retreat and success is judged on the last JUDGE actions only (see `rule_c`).
Rule B: carry drop. Gentle-release metrics: retreat penetration after the first open command.
"""
import numpy as np

S = 5.
EXTRA = 5            # actions after the oracle's retreat is finished; the last JUDGE of them are judged (Rule C)
JUDGE = 4
CARRY_LOSS_TICKS = 24
LIFT_MARGIN = .025   # sim units: an object counts as lifted when its centre is this far above its start height
V_TOL = {'peg': .005 * S, 'bipeg': .005 * S, 'pickplace': .01}   # sim units/s
W_TOL = {'peg': .5, 'bipeg': .5, 'pickplace': 1e9}
DZ_TOL = {'peg': .0006, 'bipeg': .0007}                          # metres: seated height tolerance
PLATE_BOTTOM_MM = 2.                                             # pick-and-place: object bottom within this of the plate top
HOLD_PHASE = {'peg': ('descend', 'lean', 'transport'), 'bipeg': ('h_confirm', 'h_open', 'h_clear', 'transport', 'descend', 'lean'),
              'pickplace': ('lift', 'transport', 'lower', 'settle')}


def speed_limit_mm_s(task, thr_c):
    """Steadiness limit on the 24-tick window speed (mm/s real): the smaller of the meter threshold and the task's V_TOL."""
    return min(thr_c, V_TOL[task] / S * 1000.)


def action_ok(a, task, thr_c):
    """One judged action `a` (dict with weld, ins, success, wspeed, w and, per task, dz_m or plate) satisfies Rule C."""
    if a['weld'] or any(a['ins']): return False
    if not a['success']: return False
    if any(ws > speed_limit_mm_s(task, thr_c) for ws in a['wspeed']): return False
    if any(w > W_TOL[task] for w in a['w']): return False
    if task == 'peg': return a['dz_m'] < DZ_TOL['peg']
    if task == 'bipeg': return abs(a['dz_m']) < DZ_TOL['bipeg']
    if task == 'pickplace': return all(p['touch'] and p['bottom_mm'] <= PLATE_BOTTOM_MM for p in a['plate'])
    return False


def rule_c(acts, task, thr_c, extra, *, released=False, oracle_done=False, handover_confirmed=False):
    """Rule C verdict over the per-action trace `acts`.

    `extra` counts the actions after the oracle finished; fewer than EXTRA means the episode ended before the judged window and the verdict is False.
    The window is the last JUDGE actions; each must satisfy `action_ok`. On top: peg needs a recorded release, bipeg needs the oracle done and a
    confirmed handover, pickplace needs the oracle done."""
    last = acts[-JUDGE:] if len(acts) >= JUDGE and extra >= EXTRA else []
    verdict = bool(last) and all(action_ok(a, task, thr_c) for a in last)
    if task == 'peg': verdict = verdict and bool(released)
    if task == 'bipeg': verdict = verdict and bool(oracle_done) and bool(handover_confirmed)
    if task == 'pickplace': verdict = verdict and bool(oracle_done)
    return bool(verdict)


def carry_loss_runs(task, phases, k_per_tick, both, sup, z, n_obj):
    """Longest run (ticks) per object during which fewer than both jaws of any arm touched it and it was not supported,
    counted only from the first tick it was lifted by LIFT_MARGIN during a holding phase, while the oracle is still in a holding phase.

    phases[t]: oracle phase; k_per_tick[t]: object index the oracle works on (pickplace); both[t][oi]: per-arm 'both jaws strict' bools;
    sup[t][oi]: supported by a non-robot, non-object body; z[oi][t]: object height."""
    hold_phase = HOLD_PHASE[task]
    out = []
    for oi in range(n_obj):
        run = 0; worst = 0; started = False
        zi = np.asarray(z[oi])
        z0 = zi[:5].mean()
        for t, ph in enumerate(phases):
            if task == 'pickplace' and k_per_tick[t] != oi: run = 0; continue
            lifted = zi[t] > z0 + LIFT_MARGIN
            if lifted and ph in hold_phase: started = True
            if not started or ph not in hold_phase: run = 0; continue
            held = bool(np.asarray(both[t][oi]).any()) or bool(sup[t][oi])
            run = 0 if held else run + 1
            worst = max(worst, run)
        out.append(worst)
    return out


def is_drop(runs):
    return bool(any(r >= CARRY_LOSS_TICKS for r in runs))


def retreat_penetration(pen, pen_obj, release_ticks):
    """(robot-vs-world, jaw-vs-object) penetration maxima from the first release tick on, in sim units; None entries without a release."""
    if not release_ticks: return None, None
    t0 = min(release_ticks)
    return float(np.max(pen[t0:])), float(np.max(pen_obj[t0:]))

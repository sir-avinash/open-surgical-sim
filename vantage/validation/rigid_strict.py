"""Rule C strict success for the rigid vantage tasks (Peg, BiPeg far, PickAndPlace): the episode continues after the oracle's release and retreat,
and success is judged on the last JUDGE actions only:

  * no weld active and no instrument contact on any judged object,
  * the env success predicate true,
  * object steady (24-tick window speed below min(task limit, meter threshold), angular speed below limit),
  * seated / on the plate within the task tolerance.
Besides Rule C the run records the causality meter (`vantage.validation.causality_meter`), carry-drop detection (fewer than both jaws on the
object for >= 24 consecutive ticks while the oracle still holds) and gentle-release metrics (release height and speed, retreat penetration).
`stock` = unmodified env and oracle (through the same predicate and meter); `strict` = `vantage.tasks.strict_grip`.

usage: python -m vantage.validation.rigid_strict --task peg|bipeg|pickplace --mode stock|strict [--cap 10] --seeds 0-11 --out DIR [--tag name]
"""
import argparse
import json
import os
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

from vantage.validation import causality_meter as AIC

S = 5.
EXTRA = 5            # actions after the oracle's retreat is finished; the last 4 are judged (Rule C)
JUDGE = 4
CARRY_LOSS_TICKS = 24
V_TOL = {'peg': .005 * S, 'bipeg': .005 * S, 'pickplace': .01}   # sim units/s
W_TOL = {'peg': .5, 'bipeg': .5, 'pickplace': 1e9}
MAX_STEPS = {'peg': 120, 'bipeg': 240, 'pickplace': 160}


def parse(s):
    out = []
    for p in s.split(','):
        a, _, b = p.partition('-'); out += list(range(int(a), int(b or a) + 1))
    return out


def build(task, seed, mode, cap):
    from vantage.tasks import strict_grip as sg
    if task == 'peg':
        from surgical_sim.envs import make
        from vantage.oracles.peg_transfer_gentle import GentlePegOracle
        env = make('PegTransfer-v0', seed=seed, allow_experimental=True, source='main') if mode == 'stock' else sg.make_peg(seed, cap)
        pol = GentlePegOracle()
        fin = lambda: pol.retreat_steps > pol.RETREAT_STEPS
    elif task == 'bipeg':
        from vantage.tasks.bipeg_transfer_far import BiPegTransferFar
        from vantage.oracles.bipeg_transfer_gentle import GentleBiPegOracle
        env = BiPegTransferFar(seed=seed) if mode == 'stock' else sg.make_bipeg(seed, cap, form_dwell=int(os.environ.get('BIPEG_DWELL', '3')))
        pol = GentleBiPegOracle()
        fin = lambda: pol.phase in ('done', 'abort')
    elif task == 'pickplace':
        from surgical_sim.envs import make
        from vantage.oracles.pick_and_place_gentle import GentlePickAndPlaceOracle
        env = make('PickAndPlaceRL-v0', seed=seed, allow_experimental=True, source='dev') if mode == 'stock' else sg.make_pickplace(seed, cap)
        pol = GentlePickAndPlaceOracle()
        fin = lambda: pol.phase == 'done'
    else:
        raise ValueError(task)
    obs = env.reset(seed=seed)
    return env, obs, pol, fin


def task_env(env):
    e = getattr(env, 'unwrapped', env)
    return getattr(e, 'legacy', e)


class Hook:
    """Per-tick extras on top of the audit Meter: per arm 'both jaws strict', any-instrument strict contact, robot-vs-world penetration."""
    def __init__(self, te, objs, arms, mt):
        self.te, self.objs, self.arms, self.mt = te, objs, arms, mt
        self.m, self.d = te.robot.solver.mj_model, te.robot.solver.mj_data
        self.rows = []; self.act = 0; self.k = None
        self.orig = te.robot.step
        te.robot.step = self._step
        self.robot = mt.native_robot

    def _step(self, *a, **k):
        out = self.orig(*a, **k)
        m, d = self.m, self.d
        both = np.zeros((len(self.objs), len(self.arms)), bool); ins = np.zeros(len(self.objs), bool); pen = 0.; pen_obj = 0.
        sup = np.zeros(len(self.objs), bool)
        touch = [[set() for _ in self.arms] for _ in self.objs]
        for c in d.contact:
            a, b = int(m.geom_bodyid[int(c.geom[0])]), int(m.geom_bodyid[int(c.geom[1])])
            ra, rb = a in self.robot, b in self.robot
            if ra != rb:
                depth = max(0., -float(c.dist))
                other_w = b if ra else a
                if other_w in self.objs: pen_obj = max(pen_obj, depth)
                else: pen = max(pen, depth)
            if c.dist > AIC.GEO_TOL_SIM: continue
            for oi, ob in enumerate(self.objs):
                other = b if a == ob else (a if b == ob else None)
                if other is None: continue
                if other in self.robot: ins[oi] = True
                elif other not in self.objs: sup[oi] = True      # supported by board / peg / plate / table
                for ai, jaws in enumerate(self.arms):
                    if other in jaws: touch[oi][ai].add(other)
        for oi in range(len(self.objs)):
            for ai, jaws in enumerate(self.arms): both[oi, ai] = len(touch[oi][ai]) == len(jaws)
        self.rows.append(dict(act=self.act, both=both, ins=ins, pen=pen, pen_obj=pen_obj, k=self.k, sup=sup))
        return out

    def close(self): self.te.robot.step = self.orig


def pk_for_speed(mt):
    T = len(mt.rows)
    return dict(com=np.array([x['com'] for x in mt.rows]), quat=np.array([x['quat'] for x in mt.rows]), rb=mt.rb)


def run_episode(task, seed, mode, cap, outdir, tag):
    t0 = time.time()
    env, obs, pol, fin = build(task, seed, mode, cap)
    te = task_env(env); s = te.SCALING
    cfg = AIC.THRESHOLDS
    c = dict(speed_thr_mm_s=cfg['speed_thr_mm_s_per_task'][task], settle_ticks=cfg['settle_ticks'], window_ticks=cfg['window_ticks'])
    mt = AIC.Meter(te)
    if task == 'pickplace':
        objs = list(te._object_native); arms = [list(te._jaw_native)]; bodies = [te.object_bodies[i]['baseLink'] for i in range(2)]
    elif task == 'bipeg':
        objs = [te._needle_native]; arms = [list(te._jaws[0]), list(te._jaws[1])]; bodies = [te.needle_bodies['baseLink']]
    else:
        objs = [te._needle_native]; arms = [list(te._jaw_native)]; bodies = [te.needle_bodies['baseLink']]
    hk = Hook(te, objs, arms, mt)
    maxs = MAX_STEPS[task]
    rec = dict(task=task, seed=seed, mode=mode, cap=cap if mode == 'strict' else 20., tag=tag, object=getattr(te, 'object_name', None))
    acts = []; extra = 0; first_success = None
    release = {}; carried = {}
    for step in range(maxs):
        mt.phase = getattr(pol, 'phase', None); hk.act = step; hk.k = getattr(pol, 'k', None)
        q0 = te.robot.state.body_q.numpy(); qd0 = te.robot.state.body_qd.numpy()
        act = pol(env, obs)
        if task == 'peg' and 'peg' not in release and act[4] >= 0 and te._activated >= 0:
            i = bodies[0]
            release['peg'] = dict(step=step + 1, height_above_seated_m=float((q0[i][2] - (te.goal[2] - .0185)) / s),
                                  speed_m_s=float(np.linalg.norm(qd0[i][:3]) / s), ang_speed=float(np.linalg.norm(qd0[i][3:])),
                                  xy_err_m=float(np.linalg.norm(q0[i][:2] - te.goal[:2]) / s), tick=len(hk.rows))
        if task == 'bipeg' and 'bipeg' not in release and pol.phase == 'release' and act[0 * 5 + 4] >= 0:
            i = bodies[0]
            release['bipeg'] = dict(step=step + 1, height_above_seated_m=float((q0[i][2] - (te.goal[2] - .0185)) / s),
                                    speed_m_s=float(np.linalg.norm(qd0[i][:3]) / s), tick=len(hk.rows))
        if task == 'pickplace' and pol.phase == 'release' and f'pp{pol.k}' not in release and act[4] >= 0:
            release[f'pp{pol.k}'] = dict(step=step + 1, tick=len(hk.rows))
        obs, _, done, info = env.step(act)
        if info['is_success'] and first_success is None: first_success = step + 1
        # ---- end-of-action state for Rule C
        row = hk.rows[-1]
        weld_active = any(getattr(ctl, 'active', False) and hasattr(ctl, 'native_child') for ctl in te.robot.force_controllers)
        qd = te.robot.state.body_qd.numpy(); q = te.robot.state.body_q.numpy()
        a = dict(step=step + 1, success=bool(info['is_success']), weld=bool(weld_active), ins=[bool(x) for x in row['ins']],
                 v=[float(np.linalg.norm(qd[b][:3])) for b in bodies], w=[float(np.linalg.norm(qd[b][3:])) for b in bodies],
                 tick=len(hk.rows), phase=getattr(pol, 'phase', None))
        if task == 'peg':
            a['dz_m'] = float((q[bodies[0]][2] - (te.goal[2] - .0185)) / s)
        if task == 'bipeg':
            a['dz_m'] = float((q[bodies[0]][2] - (te.goal[2] - .0185)) / s)
        if task == 'pickplace':
            g = pol.geo
            a['plate'] = [dict(touch=bool(g.touching(env, k)), bottom_mm=float((g.bottom(env, k) - pol.plate_top[k]) / s * 1000)) for k in range(2)]
        acts.append(a)
        if fin(): extra += 1
        if extra >= EXTRA: break
    ticks = len(hk.rows)
    # ---- Rule C
    last = acts[-JUDGE:] if len(acts) >= JUDGE and extra >= EXTRA else []
    def ok_action(a):
        if a['weld'] or any(a['ins']): return False
        if not a['success']: return False
        if any(ws > min(thr_c, V_TOL[task] / S * 1000.) for ws in a['wspeed']): return False
        if any(w > W_TOL[task] for w in a['w']): return False
        if task in ('peg',): return a['dz_m'] < .0006
        if task == 'bipeg': return abs(a['dz_m']) < .0007
        if task == 'pickplace': return all(p['touch'] and p['bottom_mm'] <= 2. for p in a['plate'])
        return False
    # amendment 1: steadiness = 24-tick window speed (the meter's own measure, averages out the solver jitter) below min(V_TOL real, meter threshold)
    wsp_all = AIC.windowed_speed(pk_for_speed(mt), 24)
    thr_c = cfg['speed_thr_mm_s_per_task'][task]
    for a in acts:
        a['wspeed'] = [float(wsp_all[a['tick'] - 1, mt.native_obj.index(o)]) for o in objs]
    vlim = V_TOL[task] / S * 1000. if False else None
    ruleC = bool(last) and all(ok_action(a) for a in last)
    if task == 'peg': ruleC = ruleC and 'peg' in release
    if task == 'bipeg': ruleC = ruleC and pol.phase == 'done' and pol.handover_info is not None and pol.handover_info.get('confirmed')
    if task == 'pickplace': ruleC = ruleC and pol.phase == 'done'
    # old (stock) predicate for the before/after comparison: env success at the end of the oracle's retreat, as the existing checkers
    rec.update(steps=len(acts), finished=bool(extra >= EXTRA), first_success=first_success, success_env_last=bool(acts[-1]['success']),
               success_strict=bool(ruleC), ruleC_last_actions=[dict(success=a['success'], weld=a['weld'], ins=a['ins'], v=a['v'], w=a['w'],
               **{k: a[k] for k in a if k in ('wspeed', 'dz_m', 'plate', 'yaw_err', 'tilt', 'dz', 'board_contact')}) for a in acts[-JUDGE:]],
               phase_final=getattr(pol, 'phase', None), release=release, ticks=ticks)
    # ---- Rule B: carry drop (fewer than both jaws of any arm on the object for >= 24 consecutive ticks while the oracle still holds)
    hold_phase = {'peg': ('descend', 'lean', 'transport'), 'bipeg': ('h_confirm', 'h_open', 'h_clear', 'transport', 'descend', 'lean'),
                  'pickplace': ('lift', 'transport', 'lower', 'settle')}[task]
    # per tick phase from the meter rows
    phases = [x['phase'] for x in mt.rows]
    drops = []
    for oi in range(len(objs)):
        run = 0; worst = 0; started = False
        ix = mt.native_obj.index(objs[oi])
        z = np.array([x['com'][ix][2] for x in mt.rows])
        z0 = z[:5].mean()
        for t, (r, ph) in enumerate(zip(hk.rows, phases)):
            if task == 'pickplace' and r['k'] != oi: run = 0; continue
            lifted = z[t] > z0 + .025
            if lifted and ph in hold_phase: started = True
            if not started or ph not in hold_phase: run = 0; continue
            held = bool(r['both'][oi].any()) or bool(r['sup'][oi])      # amendment 1: a seated/supported object is not dropped
            run = 0 if held else run + 1
            worst = max(worst, run)
        drops.append(worst)
    rec['carry_max_loss_ticks'] = drops
    rec['drop'] = bool(any(d >= CARRY_LOSS_TICKS for d in drops))
    # ---- gentle metrics
    open_tick = min([r['tick'] for r in release.values()] or [None]) if release else None
    pen = np.array([r['pen'] for r in hk.rows])
    rec['retreat_penetration_sim'] = float(pen[open_tick:].max()) if open_tick is not None else None
    rec['retreat_penetration_mm_SI'] = None if open_tick is None else float(pen[open_tick:].max() / S * 1000)
    rec['penetration_all_sim'] = float(pen.max())
    pen_obj = np.array([r['pen_obj'] for r in hk.rows])
    rec['retreat_jaw_object_penetration_mm_SI'] = None if open_tick is None else float(pen_obj[open_tick:].max() / S * 1000)
    if task == 'bipeg':
        rec['handover'] = pol.handover_info; rec['release_info'] = pol.release_info; rec['lean_info'] = pol.lean_info
    if task == 'peg':
        rec['release_info'] = pol.release_info; rec['lean_info'] = pol.lean_info
    if task == 'pickplace':
        rec['release_log'] = pol.rel_log
        rec['release_height_mm_real'] = [float(x.get('step_height', np.nan)) / s * 1000 for x in pol.rel_log]
    rec['weld_log'] = getattr(te, 'weld_log', None)
    # ---- meter
    pk = mt.pack(); pk['steps'] = len(acts); pk['first_success'] = first_success
    sm = {('strict' if t is None else f'{t}mm'): AIC.summarize(pk, c, t) for t in (None,)}
    rec['meter'] = {k: dict(moving=v['moving_object_ticks'], pct=v['pct'], longest_uncaused_run=v['longest_uncaused_run_ticks'],
                            counts=v['counts'], per_body=v['per_body']) for k, v in sm.items()}
    st = sm['strict']
    wsp = AIC.windowed_speed(pk, 24)[-1]
    rec['final_window_speed_mm_s'] = {pk['names'][mt.native_obj.index(o)] if False else str(mt.names[mt.native_obj.index(o)]): float(wsp[mt.native_obj.index(o)]) for o in objs}
    rec['uncaused_ticks'] = int(st['counts']['UNCAUSED'] + st['counts']['WELD_ONLY'])
    rec['uncaused_pct'] = float(st['pct']['UNCAUSED_incl_WELD_ONLY'])
    rec['meter_pass'] = rec['uncaused_ticks'] == 0
    wr = AIC.weld_report(pk, c)
    rec['welds'] = wr
    try:
        rec['jaw_over_weld_force'] = [float(w['jaw_contact_force_mean_over_weld_ticks'] / max(w['weld_force_mean'], 1e-9)) for w in wr]
    except Exception:
        rec['jaw_over_weld_force'] = None
    rec['seconds'] = round(time.time() - t0, 1)
    if seed == 0 or not ruleC or not rec['meter_pass']:
        npz = f'{outdir}/{tag}_{task}_seed{seed}.npz'
        np.savez_compressed(npz, **{k: np.array(v, dtype=object) if k in ('phase', 'weld_info', 'per_jaw', 'names', 'jaw_keys') else v for k, v in pk.items() if v is not None})
    hk.close(); mt.close()
    try: env.close()
    except Exception: pass
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--mode', default='strict'); ap.add_argument('--cap', type=float, default=10.)
    ap.add_argument('--seeds', default='0-11'); ap.add_argument('--out', required=True); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or (f'{a.mode}' if a.mode == 'stock' else f'strict_cap{a.cap:g}')
    for sd in parse(a.seeds):
        fn = f'{a.out}/{tag}_{a.task}_seed{sd}.json'
        if os.path.exists(fn):
            print('skip', fn, flush=True); continue
        try:
            rec = run_episode(a.task, sd, a.mode, a.cap, a.out, tag)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec = dict(task=a.task, seed=sd, mode=a.mode, cap=a.cap, tag=tag, error=f'{type(e).__name__}: {e}'[:400], success_strict=False)
        json.dump(AIC.jl(rec), open(fn, 'w'), indent=1)
        print(a.task, tag, 'seed', sd, 'strict', rec.get('success_strict'), 'env_last', rec.get('success_env_last'), 'drop', rec.get('drop'),
              'uncaused', rec.get('uncaused_ticks'), f"{rec.get('uncaused_pct', 0):.1f}%", 'ticks', rec.get('ticks'), f"{rec.get('seconds')}s", rec.get('error', ''), flush=True)


if __name__ == '__main__':
    main()

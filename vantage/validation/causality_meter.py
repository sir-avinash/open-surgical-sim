"""Instrument-causality meter for the rigid vantage tasks.

Question: is every non-instrument object motion physically caused by an instrument? Per physics tick (1/240 s, one
robot.step) and per non-robot body the meter records, from live engine state (never from the oracle):
  speed      effective speed mm/s real = max(|v_com|, |w|*r_bound, |d com|/dt)   (the last term catches pose writes/teleports)
  f_tool     summed normal contact force (sim units) on this body from any instrument body (CoupledContactMotor.last_contacts)
  gap_tool   min surface distance to any instrument geom (mm real), from mj_geomDistance on the post-step state (contacts
             at/below the engine margin included); contact_geo = mj contact with dist <= GEO_TOL
  weld       an active BoundedWeld / native weld whose child (or parent) is this body, with force and stand-off
  adj        body-body contacts (force>0 or geometric contact) used to propagate CHAINED
Classification is done offline by `classify`; thresholds (`THRESHOLDS`) are 5x the largest resting-body 24-tick-window speed measured
over 50 idle ticks per task.
CLASSES: GRIP_CAUSED_weld (instrument contact AND a weld active), GRIP_CAUSED (instrument contact, no weld), WELD_ONLY (weld,
no instrument contact -> counts as UNCAUSED for the verdict), CHAINED (no direct contact; touching a caused body this tick, or
within settle window W of the last caused tick of itself or of the body it rests on), UNCAUSED.
"""
import json

import mujoco
import numpy as np

S = 5.0
GEO_TOL_SIM = 0.001                 # = engine collision margin of the block meshes (sim units; 0.2 mm real)

THRESHOLDS = {
    'window_ticks': 24,
    'settle_ticks': 47,
    'speed_thr_mm_s_per_task': {'bipeg': 3.0392066780607454, 'needlepick': 2.453564049578128, 'peg': 2.3432044516665105,
                                'pickplace': 29.567361171932262, 'regrasp': 0.2158089874414024, 'rings': 0.03337860107421875},
    'geo_tol_sim': GEO_TOL_SIM,
}


def jl(x):
    """JSON-safe copy of nested dict / list / numpy data."""
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else (float(o) if isinstance(o, (np.floating,)) else str(o))))


class Meter:
    """Per-tick recorder installed on env.robot.step (instance attribute); needs env.robot (NewtonRobot)."""
    def __init__(self, env, extra_objects=None):
        self.env = env; r = env.robot; self.r = r
        self.m, self.d = r.solver.mj_model, r.solver.mj_data
        self.map = r.solver.mjc_body_to_newton.numpy()[0]            # native -> newton body index
        m = self.m
        nat_name = lambda b: m.body(int(b)).name
        self.native_robot = {b for b in range(m.nbody) if nat_name(b).startswith('psm') or nat_name(b).startswith('ecm')}
        self.native_obj = []
        for b in range(1, m.nbody):
            if b in self.native_robot or int(self.map[b]) < 0: continue
            if m.body_mass[b] <= 0: continue
            if not any(m.geom_bodyid[g] == b for g in range(m.ngeom)): continue
            self.native_obj.append(b)
        self.names = [nat_name(b) for b in self.native_obj]
        self.idx = {b: i for i, b in enumerate(self.native_obj)}
        self.newton_idx = [int(self.map[b]) for b in self.native_obj]
        self.geoms_of = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for b in self.native_obj}
        self.robot_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.native_robot]
        self.jaw_native = [b for b in self.native_robot if 'gripper' in nat_name(b)]
        self.rb = np.array([max(m.geom_rbound[g] for g in self.geoms_of[b]) for b in self.native_obj])
        self.prev = None; self.prev_t = None
        self.rows = []; self.welds = []; self.t = 0
        self.fix_native = {b for b in range(m.nbody) if b not in self.native_robot}
        self.orig_step = r.step
        r.step = self._step
        self.phase = None; self.arm_names = sorted({n.split('_psm_tool')[0] for n in map(nat_name, self.native_robot) if '_psm_tool' in n} or {'psm'})

    def close(self): self.r.step = self.orig_step

    # -- one tick ---------------------------------------------------------------------------------------------------------
    def _step(self, *a, **k):
        out = self.orig_step(*a, **k)
        try: self.tick()
        except Exception as e:
            import traceback; traceback.print_exc(); raise
        return out

    def _tool_contacts(self):
        """force and contact dict per object index: (f_tool_total, f_jaw, geo_contact_tool, adj list)."""
        m, d, r = self.m, self.d, self.r
        n = len(self.native_obj)
        f_tool = np.zeros(n); f_jaw = np.zeros(n); geo = np.zeros(n, bool); jawgeo = np.zeros(n, bool)
        adj = np.zeros((n, n), bool)
        mc = r.motor_controller
        lc = getattr(mc, 'last_contacts', None)
        per_jaw = {}
        if lc is not None:
            for c in lc:
                a, b = c['bodies']; f = abs(float(c['normal_force']))
                if f <= 0: continue
                for x, y in ((a, b), (b, a)):
                    if x in self.idx:
                        i = self.idx[x]
                        if y in self.native_robot:
                            f_tool[i] += f
                            if y in self.jaw_native: f_jaw[i] += f; per_jaw[(i, y)] = per_jaw.get((i, y), 0.) + f
                        elif y in self.idx: adj[i, self.idx[y]] = True
        for c in d.contact:
            if c.dist > GEO_TOL_SIM: continue
            a, b = [int(m.geom_bodyid[int(g)]) for g in c.geom]
            for x, y in ((a, b), (b, a)):
                if x in self.idx:
                    i = self.idx[x]
                    if y in self.native_robot:
                        geo[i] = True
                        if y in self.jaw_native: jawgeo[i] = True
                    elif y in self.idx: adj[i, self.idx[y]] = True
        return f_tool, f_jaw, geo, jawgeo, adj, per_jaw

    def _gap_tool(self, near):
        """min surface distance (mm real) object -> any instrument geom for objects flagged near; distmax 8 mm real."""
        m, d = self.m, self.d
        dmax = 0.008 * S
        fromto = np.zeros(6)
        gap = np.full(len(self.native_obj), 8.0)
        for i, b in enumerate(self.native_obj):
            if not near[i]: continue
            best = dmax
            for g in self.geoms_of[b]:
                for h in self.robot_geoms:
                    if (m.geom_contype[g] & m.geom_conaffinity[h]) == 0 and (m.geom_contype[h] & m.geom_conaffinity[g]) == 0 and False: continue
                    dd = mujoco.mj_geomDistance(m, d, g, h, dmax, fromto)
                    if dd < best: best = dd
            gap[i] = best / S * 1000
        return gap

    def tick(self):
        r, d = self.r, self.d
        bq = r.state.body_q.numpy(); bqd = r.state.body_qd.numpy()
        # post-step geometry for geomDistance / contacts is the mj_data after motor.after_step (forward); make sure kinematics are current
        com = np.array([d.xipos[b] for b in self.native_obj])
        v = np.array([np.linalg.norm(bqd[i, :3]) for i in self.newton_idx]); w = np.array([np.linalg.norm(bqd[i, 3:]) for i in self.newton_idx])
        dcom = np.zeros(len(com)) if self.prev is None else np.linalg.norm(com - self.prev, axis=1) * 240
        self.prev = com.copy()
        speed = np.maximum.reduce([v, w * self.rb, dcom]) / S * 1000
        f_tool, f_jaw, geo, jawgeo, adj, per_jaw = self._tool_contacts()
        # proximity only for bodies that matter (moving or near a robot): cheap prefilter by body-centre distance to robot bodies
        rob_pos = np.array([d.xipos[b] for b in self.native_robot])
        near = np.array([np.min(np.linalg.norm(rob_pos - com[i], axis=1)) < 0.25 * S for i in range(len(com))])
        gap = self._gap_tool(near)
        # welds
        wl = []
        for ctl in self.r.force_controllers:
            if getattr(ctl, 'active', False) and hasattr(ctl, 'native_child'):
                ch, pa = ctl.native_child, ctl.native_parent
                tgt = ch if ch in self.idx else (pa if pa in self.idx else None)
                other = pa if tgt == ch else ch
                anchor = ctl.last_anchors[0] if np.any(ctl.last_anchors) else d.xipos[other]
                tips = [d.xpos[b] for b in self.native_robot if 'tool_tip' in self.m.body(int(b)).name]
                wl.append(dict(obj=self.idx.get(tgt, -1), cls=type(ctl).__name__, cap=float(ctl.max_force),
                               force=float(np.linalg.norm(ctl.last_force[:3])), force6=float(np.linalg.norm(ctl.last_force)),
                               anchor_tip_mm=float(min(np.linalg.norm(np.array(tips) - anchor, axis=1)) / S * 1000) if tips else -1.))
        for e in range(self.m.neq):
            if d.eq_active[e] and self.m.eq_type[e] == 1:
                a, b = int(self.m.eq_obj1id[e]), int(self.m.eq_obj2id[e])
                tgt = b if b in self.idx else (a if a in self.idx else None)
                wl.append(dict(obj=self.idx.get(tgt, -1), cls='native_eq_weld', cap=float('nan'), force=float('nan'), force6=float('nan'), anchor_tip_mm=-1.))
        j = r.measured_joints()
        jaw = {k: float(v) for k, v in j.items() if 'gripper' in k}
        quat = np.array([bq[i, 3:7] for i in self.newton_idx])
        self.rows.append(dict(t=self.t, speed=speed, com=com.copy(), quat=quat, f_tool=f_tool, f_jaw=f_jaw, geo=geo, jawgeo=jawgeo, gap=gap, adj=adj, welds=wl, jaw=jaw,
                              phase=self.phase, per_jaw={f'{k[0]}:{self.m.body(k[1]).name}': v for k, v in per_jaw.items()}))
        self.t += 1

    def pack(self):
        T = len(self.rows); n = len(self.native_obj)
        out = dict(names=self.names, T=T)
        for k in ('speed', 'f_tool', 'f_jaw', 'gap', 'com', 'quat'): out[k] = np.array([x[k] for x in self.rows])
        out['rb'] = self.rb
        for k in ('geo', 'jawgeo'): out[k] = np.array([x[k] for x in self.rows])
        out['adj'] = np.array([x['adj'] for x in self.rows])
        wf = np.zeros((T, n)); ws = np.zeros((T, n), bool); wst = np.full((T, n), np.nan)
        for t, x in enumerate(self.rows):
            for w_ in x['welds']:
                if w_['obj'] >= 0: ws[t, w_['obj']] = True; wf[t, w_['obj']] = w_['force']; wst[t, w_['obj']] = w_['anchor_tip_mm']
        out['weld'] = ws; out['weld_force'] = wf; out['weld_anchor_tip_mm'] = wst
        out['phase'] = [x['phase'] for x in self.rows]
        out['jaw_open'] = np.array([[x['jaw'].get(k, np.nan) for k in sorted(self.rows[0]['jaw'])] for x in self.rows]) if self.rows else None
        out['jaw_keys'] = sorted(self.rows[0]['jaw']) if self.rows else []
        out['weld_info'] = [x['welds'] for x in self.rows]
        out['per_jaw'] = [x['per_jaw'] for x in self.rows]
        return out


def windowed_speed(rec, K):
    """Trailing-window speed mm/s real: max(|d com|, rot angle * r_bound) over K ticks / (K/240 s). Averages out the solver contact jitter."""
    com, q, rb = rec['com'], rec['quat'], rec['rb']; T, n = com.shape[:2]
    sp = np.zeros((T, n))
    for t in range(K, T):
        dc = np.linalg.norm(com[t] - com[t - K], axis=1)
        dot = np.abs((q[t] * q[t - K]).sum(1)).clip(0, 1); ang = 2 * np.arccos(dot)
        sp[t] = np.maximum(dc, ang * rb) / (K / 240.) / S * 1000
    return sp


def dilate(x, K):
    """x[t] -> any(x[t-K+1..t]) along axis 0."""
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), x.astype(int)]), axis=0)
    lo = np.maximum(np.arange(1, len(x) + 1) - K, 0)
    return (c[1:] - c[lo]) > 0


def classify(rec, cfg, tol_mm=None):
    """Offline classification. tol_mm None = strict contact (force>0 or geometric contact <= engine margin); else proximity: gap<=tol."""
    thr = cfg['speed_thr_mm_s']; W = int(cfg['settle_ticks']); K = int(cfg['window_ticks'])
    sp = windowed_speed(rec, K); T, n = sp.shape
    if tol_mm is None: contact = (rec['f_tool'] > 0) | rec['geo']
    else: contact = (rec['f_tool'] > 0) | rec['geo'] | (rec['gap'] <= tol_mm)
    contact_raw = contact
    contact = dilate(contact, K)       # motion over the trailing window must be explained by contact inside that window
    moving = sp > thr
    weld = dilate(rec['weld'], K)
    caused = contact                   # instrument contact within the trailing window (any instrument link)
    cls = np.full((T, n), '', dtype='<U16')
    root = contact_raw.copy()          # instantaneous instrument contact = roots for chain propagation
    last = np.full(n, -10**9)
    chain = np.zeros((T, n), bool)
    for t in range(T):
        c = root[t].copy()
        # propagate through body-body contacts from caused bodies (fixpoint)
        for _ in range(n):
            nxt = c | (rec['adj'][t] & c[None, :]).any(1)
            if (nxt == c).all(): break
            c = nxt
        direct = caused[t]; ch = c & ~root[t]
        # recent-cause window (settling after release): own or partner's last caused tick within W
        recent = (t - last) <= W
        near_recent = recent | (rec['adj'][t] & recent[None, :]).any(1)
        chain[t] = ch | (near_recent & ~direct)
        last[c] = t
    for t in range(T):
        for i in range(n):
            if not moving[t, i]: continue
            if caused[t, i] and weld[t, i]: cls[t, i] = 'GRIP_CAUSED_weld'
            elif caused[t, i]: cls[t, i] = 'GRIP_CAUSED'
            elif weld[t, i]: cls[t, i] = 'WELD_ONLY'
            elif chain[t, i]: cls[t, i] = 'CHAINED'
            else: cls[t, i] = 'UNCAUSED'
    return cls, moving


def summarize(rec, cfg, tol_mm=None, names=None):
    cls, moving = classify(rec, cfg, tol_mm)
    T, n = cls.shape
    tot = int(moving.sum())
    keys = ['GRIP_CAUSED_weld', 'GRIP_CAUSED', 'WELD_ONLY', 'CHAINED', 'UNCAUSED']
    cnt = {k: int((cls == k).sum()) for k in keys}
    pct = {k: (100. * cnt[k] / tot if tot else 0.) for k in keys}
    pct['UNCAUSED_incl_WELD_ONLY'] = pct['UNCAUSED'] + pct['WELD_ONLY']
    unc = ((cls == 'UNCAUSED') | (cls == 'WELD_ONLY')).any(1)
    run = best = 0; best_end = -1
    for t, u in enumerate(unc):
        run = run + 1 if u else 0
        if run > best: best = run; best_end = t
    per_body = {}
    for i in range(n):
        mv = int(moving[:, i].sum())
        if mv:
            per_body[rec['names'][i]] = dict(moving_ticks=mv, **{k: int((cls[:, i] == k).sum()) for k in keys})
    return dict(ticks=int(T), moving_object_ticks=tot, counts=cnt, pct=pct, longest_uncaused_run_ticks=int(best), longest_uncaused_run_s=best / 240.,
                longest_uncaused_run_end_tick=int(best_end), per_body=per_body)


def weld_report(rec, cfg):
    """Per weld object: creation tick, stand-off (anchor->tip, and min surface gap object->instrument) at creation and max over hold, jaw-open ticks, contact ticks, force stats."""
    out = []
    n = len(rec['names']); T = rec['T']; weld = rec['weld']
    jk = rec['jaw_keys']; jo = rec['jaw_open']
    for i in range(n):
        ts = np.flatnonzero(weld[:, i])
        if not len(ts): continue
        contact = (rec['f_tool'][:, i] > 0) | rec['geo'][:, i]
        # jaws open: any gripper joint beyond the 'open' threshold used by the oracles (0.33 rad of 0.349 limit is fully open); report the fraction of weld ticks with the commanded jaw angle sum > 0.33*2*0.5 (half open) -> reported raw as min/mean
        out.append(dict(obj=rec['names'][i], first_tick=int(ts[0]), last_tick=int(ts[-1]), weld_ticks=int(len(ts)),
                        weld_ticks_with_contact=int(contact[ts].sum()), weld_ticks_without_contact=int((~contact[ts]).sum()),
                        standoff_gap_mm_at_creation=float(rec['gap'][ts[0], i]), standoff_gap_mm_max_hold=float(rec['gap'][ts, i].max()),
                        anchor_to_tip_mm_at_creation=float(rec['weld_anchor_tip_mm'][ts[0], i]), anchor_to_tip_mm_max_hold=float(np.nanmax(rec['weld_anchor_tip_mm'][ts, i])),
                        weld_force_mean=float(rec['weld_force'][ts, i].mean()), weld_force_max=float(rec['weld_force'][ts, i].max()),
                        jaw_contact_force_mean_over_weld_ticks=float(rec['f_jaw'][ts, i].mean()), tool_contact_force_mean_over_weld_ticks=float(rec['f_tool'][ts, i].mean()),
                        jaw_keys=jk, jaw_angle_min_over_hold=[float(x) for x in np.nanmin(jo[ts], axis=0)], jaw_angle_max_over_hold=[float(x) for x in np.nanmax(jo[ts], axis=0)]))
    return out

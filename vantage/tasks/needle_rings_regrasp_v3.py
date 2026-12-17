"""NeedleRings v3: the curved needle is driven along its own circle through the hoop (pure rotation about a fixed arc centre).

Right tool = psm (image right), left tool = psm2. Red ball / target ring as before (the ring the ball marks).
Needle: open 180 deg arc, R = 0.042 (sim units); arc parameter a in [-90 (sharp tip), +90 (blunt end)].
Circle plane: contains the opening line h' (horizontal, through the ring centre, 33 deg from the ring axis) and is tilted TAU deg
from vertical about h'; arc centre C = rc + R*w, w = the plane's "up". The circle's lowest point is the ring centre, tangent h', so the
wire passes through the opening along h' and the tip then rises on the far side and leaves over the top of the hoop.
  1. right tool: grasp blunt region (a=88) from above on the tray, lift, turn the needle into the circle plane, then rotate it about
     C (tip angle -125 -> +60.5 deg) so the sharp tip goes through the opening and emerges above the hoop on the far side;
  2. left tool (psm2) grasps the emerged body (a=33, beyond the ring); right opens only after both left jaws touch, withdraws;
     left continues the SAME rotation about the SAME C (tip angle 60.5 -> 100 deg) until the blunt end has left the opening, then lifts the
     needle clear over the hoop;
  3. right tool comes in from above and grasps the blunt end (a=88); left opens only after both right jaws touch, withdraws;
  4. right tool holds the needle up: free-space rotation about its grasp point to plane vertical, chord vertical, sharp end up.
Every tool pose is commanded as the pose that places the rigidly held needle at the planned rotation about C (weld relation measured at
grasp time). Joint limits / reach were checked offline (IK) for all sweeps: right sweep, left pull and right handover pose margins 0.68 / 0.68 / 0.63 of limit.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from vantage.tasks import needle_rings_regrasp as v1
from vantage.tasks.needle_rings_regrasp import NeedleRingsRegraspOracle, BLUNT_MIN_A, GRASP_DIST_MAX, STEADY_MAX, HOLD_STEPS, TIP_UP_MAX_DEG, RING_OUTER_R, RING_HOLE_R, NEEDLE_R, arc_points_R, RING_IDS
from vantage.tasks.needle_rings_regrasp_v2 import NeedleRingsRegraspV2, NeedleRingsRegraspV2Oracle, EEF_OFFSET
from vantage.tasks.needle_rings_oracle import WIRE_R
from surgical_sim.envs.needle_rings import NeedleRingsAttachment
import os

WELD_CAP = float(os.environ.get('V3_WELD_CAP', 20.))
NU = np.deg2rad(20.)     # azimuth of the circle-plane normal projection (checked offline with TAU: both tools inside joint limits, margin <= 0.73)
TAU = np.deg2rad(-40.)     # tilt of the circle plane about the opening line h' (checked offline: both tools inside joint limits)
UPRIGHT_PHI = np.deg2rad(90.); UPRIGHT_P = np.array([2.80, -0.07, 3.76])   # upright presentation (offline IK: left 0.89, right 0.92 of joint limits)
TH0, TH1, TH2 = np.deg2rad(-125.), np.deg2rad(60.5), np.deg2rad(115.)   # tip angle: start, insertion end, pull end
A_LEFT, A_RIGHT = 33., 88.
GRIP_ADV = .008              # jaw tip goes this far past the wire so the wire lies between the jaw faces
D_LEFT = (50., 60.)      # left grasp (a=33): jaw axis polar/azimuth in the needle frame; offline: hull clearance 5.2 mm real, joint margin 0.69
D_RIGHT2 = (25., 330.)   # right regrasp (a=88) at handover 2: hull clearance 5.7 mm real along the approach, joint margin 0.67
BETA_LEFT = np.deg2rad(-35.)   # left jaw axis tilted about the wire tangent so the two tool axes diverge (tool-tool clearance); checked offline: joint margin 0.8
LIFT_PRESENT = .085
STEP_ANG = np.deg2rad(5.)
HOOP_MARGIN_MIN = .03


def handovers_ordered(hv):
    """Two handovers, right -> left then left -> right, each with the receiver's weld formed before the giver let go."""
    return bool(len(hv) >= 2 and hv[0]['from'] == 'right' and hv[0]['to'] == 'left' and hv[0].get('receiver_weld_present_before_release')
                and hv[1]['from'] == 'left' and hv[1]['to'] == 'right' and hv[1].get('receiver_weld_present_before_release'))


def v3_ok(holder, jaw_touch, arc_a_deg, dist, tip_up_deg, ordered, pull_done_step, hand2_margin, above, hold2, steady):
    """One step of the NeedleRingsRegraspV3 predicate (pure): the right tool alone holds the needle by its blunt region, tip up, after the
    two ordered handovers and the pull through the ring, with the hand-over contact clear of the hoop, the needle above the ring and steady."""
    ok = (holder == 0 and jaw_touch[0] and not jaw_touch[1] and arc_a_deg >= BLUNT_MIN_A and dist <= GRASP_DIST_MAX and
          tip_up_deg <= TIP_UP_MAX_DEG and ordered and pull_done_step is not None and (hand2_margin or 0) >= HOOP_MARGIN_MIN and above > .01 and hold2 >= 0)
    return bool(ok and steady)
RING_T = .0076
# Receiver transit via-points, only for the two rings on the left tool's side (rings 8, 9, 11, 12 and the default keep the straight transit).
# scalar = back off that far along the receiver's jaw axis behind the pre-grasp; vector = world offset from the pre-grasp
# (ring 10's right tool: the position from which ring 8's right tool starts the same move, so it does not cut through the left shaft).
VIA = {7: {'l': .10}, 10: {'l': .10, 'r': (-.1183, .0264, -.1052)}}
TARGET_SALT = 0x7a96e7   # separate RNG stream for the random target ring, so a seed's needle jitter is unchanged


def random_target_ring(seed, pool=tuple(RING_IDS)):
    """Seeded choice of the target ring (source id) among `pool`."""
    return int(np.random.default_rng([TARGET_SALT, int(seed)]).choice(sorted(pool)))


def plane_frame(rc, ra):
    n0 = np.array([np.cos(NU), np.sin(NU), 0.]); h = np.array([np.sin(NU), -np.cos(NU), 0.]); z = np.array([0., 0., 1.])
    if h @ ra < 0: h = -h
    Qt = Rotation.from_rotvec(h * TAU)
    w = Qt.apply(z); n = Qt.apply(n0)
    C = np.asarray(rc) + NEEDLE_R * w
    return h, w, n, C


def needle_rot(theta_t, h, w, n):
    tx = theta_t - 1.5 * np.pi
    xl = np.cos(tx) * h + np.sin(tx) * w; yl = -np.sin(tx) * h + np.cos(tx) * w; zl = -n
    return Rotation.from_matrix(np.stack([xl, yl, zl], 1))


def loc_pt(a):
    ph = np.deg2rad(180. - a)
    return NEEDLE_R * np.array([np.cos(ph), np.sin(ph), 0.])


def dloc_from(a, pol, az):
    """Jaw axis in the needle frame for a grasp at arc parameter a: polar angle `pol` from the plane normal (-z_loc), azimuth `az` measured from the
    in-plane radial direction towards the wire tangent. Chosen offline (IK + hull-distance scans) so the two tools' wrists/shafts diverge."""
    ph = np.deg2rad(180. - a); rad = np.array([np.cos(ph), np.sin(ph), 0.]); t = np.array([np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a)), 0.])
    return np.cos(pol) * np.array([0, 0, -1.]) + np.sin(pol) * (np.cos(az) * rad + np.sin(az) * t)


def ring_wall_clearance(pts, rc, ra):
    rel = pts - rc; s = rel @ ra; rho = np.linalg.norm(rel - np.outer(s, ra), axis=1)
    ds = np.maximum(np.abs(s) - RING_T / 2, 0.); dr = np.maximum(np.maximum(RING_HOLE_R - rho, rho - RING_OUTER_R), 0.)
    return float(np.min(np.hypot(ds, dr)) - WIRE_R)


class CappedAttachment(NeedleRingsAttachment):
    MAX_FORCE = 20.   # stock; overridden per run by V3_WELD_CAP


class NeedleRingsRegraspV3(NeedleRingsRegraspV2):
    ATTACHMENT_CLASS = CappedAttachment

    def __init__(self, seed=None, *, max_episode_steps=700, target_ring=None, ring_pool=tuple(RING_IDS)):
        """target_ring: None (default: the source port's marker, centre ring 8), a ring id in RING_IDS, or 'random'
        (seeded choice among `ring_pool`). The choice moves both self.goal and the rendered red ball."""
        if not (target_ring is None or target_ring == 'random' or target_ring in RING_IDS): raise ValueError(f'Unknown target ring {target_ring!r}')
        if not set(ring_pool) <= set(RING_IDS) or not len(ring_pool): raise ValueError(f'Bad ring pool {ring_pool!r}')
        self.target_ring_option, self.ring_pool, self._target = target_ring, tuple(ring_pool), None
        self._prev_c3 = None
        super().__init__(seed, max_episode_steps=max_episode_steps)

    def _marker_position(self):
        if self._target is None: return super()._marker_position()
        return np.array([*RING_IDS[self._target], 3.405], dtype=np.float32).astype(float)   # same place under the ring as the source's ball under ring 8

    def reset(self, seed=None):
        CappedAttachment.MAX_FORCE = WELD_CAP
        opt = self.target_ring_option
        self._target = random_target_ring(self._rng_seed if seed is None else seed, self.ring_pool) if opt == 'random' else opt
        self._close_welds()
        self.v3 = {'pull_done_step': None, 'pull_blunt_beyond_plane': None, 'hand2_margin': None, 'wall_clear_min': {'sweep1': np.inf, 'pull': np.inf, 'all': np.inf},
                   'centre_err_max': {'sweep1': 0., 'pull': 0.}, 'tip_angle_deg': {}, 'min_arc_z_end': None}
        self._hold3 = 0
        self.clear = {'min': np.inf, 'by_phase': {}, 'hist': []}; self._clr_meter = None
        return super().reset(seed)

    # ---- two-weld handover: the receiver's weld forms while the giver still holds, then the giver lets go (no free-fall step)
    def _close_welds(self):
        for w in getattr(self, 'welds', {}).values():
            try: w.release()
            except Exception: pass
        self.welds = {}; self.weld_order = []; self._wactive = set(); self._lost = {}

    def holder(self):
        return self.weld_order[0] if getattr(self, 'weld_order', None) else -1

    def _finish_step(self, grips):
        both = lambda arm: (lambda c: bool(c[0] and c[1]))(self.object_contacts(arm))
        for arm in (0, 1):    # as the source attachment: closing with both jaws on the needle ACTIVATES the arm; the weld forms at the first step both jaws still touch
            if grips[arm] >= 0:
                self._wactive.discard(arm)
                if arm in self.welds: self.welds.pop(arm).release(); self.weld_order.remove(arm)
            elif arm not in self.welds and both(arm): self._wactive.add(arm)
        if os.environ.get('V3_DEBUG'): print('   FS grips', grips, 'active', self._wactive, 'both', [both(0), both(1)], flush=True)
        for _ in range(48): self.robot.step()
        created = set()
        for arm in sorted(self._wactive):
            if arm not in self.welds and both(arm):
                self.welds[arm] = self._attach(arm, 13, 13, CappedAttachment.MAX_FORCE); self.weld_order.append(arm); created.add(arm)
        for arm in ([] if created else list(self.welds)):   # a weld is dropped when its jaws have not touched the needle for 3 consecutive steps (contact rows flicker step to step)
            self._lost[arm] = 0 if both(arm) else self._lost.get(arm, 0) + 1
            if self._lost[arm] >= 3:
                self.welds.pop(arm).release(); self.weld_order.remove(arm); self._wactive.discard(arm); self._lost[arm] = 0
        from surgical_sim.tasks.contracts import success
        self.elapsed_steps += 1; obs = self._get_obs(); done = self.elapsed_steps >= self.max_episode_steps
        return obs, self.compute_reward(obs['achieved_goal'], self.goal), done, {
            'is_success': success(obs['achieved_goal'], self.goal), 'TimeLimit.truncated': done, 'backend': 'newton', 'horizon_source': 'port rollout budget'}

    def _get_obs(self):
        obs = super()._get_obs(); obs['welds'] = sorted(getattr(self, 'welds', {}).keys()); return obs

    def close(self):
        self._close_welds(); super().close()

    def episode_report(self):
        out = super().episode_report(); v = dict(self.v3)
        v['wall_clear_min'] = {k: (None if not np.isfinite(x) else x) for k, x in v['wall_clear_min'].items()}
        out['tool_clearance_sim'] = {'min': float(self.clear['min']), 'min_mm_real': float(self.clear['min'] * 200.), 'by_phase_sim': {k: float(x) for k, x in self.clear['by_phase'].items()}}
        out['v3'] = v; out['plane'] = {'nu_deg': float(np.degrees(NU)), 'tau_deg': float(np.degrees(TAU)), 'arc_centre': getattr(self._oracle, 'C', np.zeros(3)).tolist(),
                                       'tip_angle_sweeps_deg': [float(np.degrees(TH0)), float(np.degrees(TH1)), float(np.degrees(TH2))]}
        return out

    def step(self, action):
        nh = len(self.handovers); pw = set(getattr(self, '_prev_welds', set()))
        obs, reward, done, info = super().step(action)
        for hrec in self.handovers[nh:]:      # receiver weld (formed only with both jaws on the wire) existed before the giver let go
            hrec['receiver_weld_present_before_release'] = (0 if hrec['to'] == 'right' else 1) in pw
        self._prev_welds = set(obs['welds'])
        o = self._oracle; ph = o.phase; v = self.v3
        if self._clr_meter is None: self._clr_meter = ToolClearance(self)
        cl = self._clr_meter.min_distance(); self.clear['min'] = min(self.clear['min'], cl); bp = self.clear['by_phase']; bp[ph] = min(bp.get(ph, np.inf), cl); self.clear['hist'].append(round(cl, 4))
        rc, ra = self.ring_geometry(); c, _ = self.needle_frame(); rot = self.needle_Rot(); pts = arc_points_R(c, rot)
        clr = ring_wall_clearance(pts, rc, ra); v['wall_clear_min']['all'] = min(v['wall_clear_min']['all'], clr)
        if ph in ('v3_sweep1', 'v3_pull') and getattr(o, 'C', None) is not None:
            key = 'sweep1' if ph == 'v3_sweep1' else 'pull'
            v['wall_clear_min'][key] = min(v['wall_clear_min'][key], clr)
            if obs['holder'] >= 0: v['centre_err_max'][key] = max(v['centre_err_max'][key], float(np.linalg.norm(c - o.C)))
            h_, w_, n_ = o.hwn
            xl = rot.apply([1., 0, 0]); th = (np.arctan2(xl @ w_, xl @ h_) + 1.5 * np.pi) % (2 * np.pi); th = th - 2 * np.pi if th > np.pi * 1.5 else th
            v['tip_angle_deg'][key + '_last'] = float(np.degrees(th))
        far = np.sign((self.robot.link_pose('psm2_tool_tip_link')[:3] - rc) @ ra) or 1.
        if v['pull_done_step'] is None and ph in ('v3_pull', 'v3_present') and o.pull_target_reached:
            passed, _ = self.passage(); blunt = c + rot.apply(np.r_[v1.arc_local_xy(90.), 0.])
            beyond = float(((blunt - rc) @ ra) * far)
            if (not passed) and beyond > .004: v['pull_done_step'] = self.elapsed_steps; v['pull_blunt_beyond_plane'] = beyond
        if len(self.handovers) >= 1 and v['hand2_margin'] is None and set(obs['welds']) == {0, 1}:   # handover 2 contact point: the moment the right tool's weld forms
            tip = self.robot.link_pose('psm_tool_tip_link')[:3]; v['hand2_margin'] = float(tip[2] - (rc[2] + RING_OUTER_R)); v['hand2_contact_point'] = tip.tolist()
        m = self._m; h0 = obs['holder']; a0 = m['arms'][0]; hv = self.handovers
        ordered = handovers_ordered(hv)
        above = float(np.min(pts[:, 2]) - (rc[2] + RING_OUTER_R))
        v['min_arc_z_end'] = above
        steady = self._prev_c3 is not None and float(np.linalg.norm(c - self._prev_c3)) < STEADY_MAX; self._prev_c3 = c
        ok = v3_ok(h0, obs['jaw_touch'], a0['arc_a_deg'], a0['dist'], m['tip_up_deg'], ordered, v['pull_done_step'], v['hand2_margin'], above, self._hold2, steady)
        self._hold3 = self._hold3 + 1 if ok else 0
        info.update({'v3_predicate_now': bool(ok), 'v3_parts': {'right_holds': h0 == 0, 'right_jaws': bool(obs['jaw_touch'][0]), 'left_clear': not obs['jaw_touch'][1], 'blunt': a0['arc_a_deg'] >= BLUNT_MIN_A,
                     'near': a0['dist'] <= GRASP_DIST_MAX, 'tip_up': m['tip_up_deg'] <= TIP_UP_MAX_DEG, 'ordered': bool(ordered), 'pulled': v['pull_done_step'] is not None,
                     'hoop_margin': (v['hand2_margin'] or 0) >= HOOP_MARGIN_MIN, 'above_ring': above > .01, 'steady': bool(steady)}, 'is_success': float(self._hold3 >= HOLD_STEPS)})
        return obs, reward, done, info


_orig_reset3 = NeedleRingsRegraspV3.reset
def _reset3(self, seed=None):
    self._prev_c3 = None
    obs = _orig_reset3(self, seed)
    self._oracle = NeedleRingsRegraspV3Oracle()
    self._oracle.via = dict(VIA.get(self.target_ring_id(), {}))
    return obs
NeedleRingsRegraspV3.reset = _reset3


class ToolClearance:
    """Minimum distance between the two tools' collision geometry (jaw boxes + wrist/shaft meshes), from dense surface point sets.
    Mesh vertices are subsampled to <= 3000 per mesh; box surfaces are sampled on a 5x5x5 grid. Distances in sim units (SI = sim/5)."""
    def __init__(self, env, per_mesh=3000):
        import newton
        from scipy.spatial import cKDTree
        self._tree = cKDTree
        m = env.robot.model; sb = m.shape_body.numpy(); fl = m.shape_flags.numpy(); ty = m.shape_type.numpy(); ss = m.shape_scale.numpy(); st = m.shape_transform.numpy()
        labels = [n.split('/')[-1] for n in m.body_label]; self.sets = {0: [], 1: []}
        for i in range(len(sb)):
            if sb[i] < 0 or not fl[i] & newton.ShapeFlags.COLLIDE_SHAPES: continue
            n = labels[sb[i]]
            arm = 1 if n.startswith('psm2_') else (0 if n.startswith('psm_') else None)
            if arm is None: continue
            t = newton.GeoType(int(ty[i])).name
            if t in ('MESH', 'CONVEX_MESH'):
                v = np.asarray(m.shape_source[i].vertices, float) * ss[i]; v = v[:: max(1, len(v) // per_mesh)]
            elif t == 'BOX':
                g = np.linspace(-1, 1, 5); v = np.array([[a, b, c] for a in g for b in g for c in g]) * ss[i]
            else: continue
            Rl = Rotation.from_quat(st[i][3:]); v = Rl.apply(v) + st[i][:3]
            self.sets[arm].append((int(sb[i]), v))
        self.env = env

    def world(self, arm):
        q = self.env.robot.state.body_q.numpy(); out = []
        for b, v in self.sets[arm]:
            out.append(q[b][:3] + Rotation.from_quat(q[b][3:]).apply(v))
        return np.concatenate(out)

    def min_distance(self):
        a = self.world(0); b = self.world(1)
        d, _ = self._tree(a).query(b); return float(d.min())


def interp(p0, r0, p1, r1, dp=.02, dr=np.deg2rad(6.)):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / dp, (r1 * r0.inv()).magnitude() / dr))))
    rv = (r1 * r0.inv()).as_rotvec()
    return [(p0 + (p1 - p0) * k / n, Rotation.from_rotvec(rv * k / n) * r0) for k in range(1, n + 1)]


class NeedleRingsRegraspV3Oracle(NeedleRingsRegraspV2Oracle):
    V3 = ('v3_rel', 'v3_to_start', 'v3_sweep1', 'v3_l_pre', 'v3_l_adv', 'v3_l_close', 'v3_r_open', 'v3_r_wd', 'v3_rel2', 'v3_pull', 'v3_present',
          'v3_upright', 'v3_r_pre', 'v3_r_adv', 'v3_r_close', 'v3_l_open', 'v3_l_wd', 'v3_rel3', 'v3_final', 'v3_hold', 'v3fail')

    def __init__(self):
        super().__init__()
        self.via = {}
        self.pt = {}; self.seq = None; self.rel = {}; self.C = None; self.hwn = None; self.pull_target_reached = False; self.k_seq = 0

    @property
    def pose_target(self): return dict(self.pt)   # read by the env each step (class attr on the base oracle is overridden by this property)

    # ---- helpers
    def _needle(self, obs): return np.asarray(obs['needle_center'], float), Rotation.from_quat(obs['needle_quat'])

    def _capture(self, obs, arm):
        e = obs['eef_poses'][arm]; Re = Rotation.from_quat(e[3:]); nc, Rn = self._needle(obs)
        self.rel[arm] = {'R': Re.inv() * Rn, 'p': Re.inv().apply(nc - e[:3]), 'd0': self._grasp_dist_arm(obs, arm)}

    def _eef(self, arm, nc, Rn):
        rel = self.rel[arm]; Re = Rn * rel['R'].inv(); return nc - Re.apply(rel['p']), Re

    def _grasp_pose(self, obs, a, beta=0., dpol=None):
        nc, Rn = self._needle(obs); G = nc + Rn.apply(loc_pt(a))
        if dpol is not None:      # general jaw axis (needle frame); gap = tangent x axis so the wire lies between the jaw faces
            t = Rn.apply([np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a)), 0.]); t /= np.linalg.norm(t)
            d = Rn.apply(dloc_from(a, np.deg2rad(dpol[0]), np.deg2rad(dpol[1]))); g = np.cross(t, d); g /= np.linalg.norm(g)
            return G, d, Rotation.from_matrix(np.stack([g, d, np.cross(g, d)], 1))
        d = Rn.apply([0., 0., -1.])
        g = Rn.apply(np.r_[loc_pt(a)[:2], 0.] / NEEDLE_R)
        if beta != 0.:
            t = Rn.apply([np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a)), 0.]); Q = Rotation.from_rotvec(t / np.linalg.norm(t) * beta); g = Q.apply(g); d = Q.apply(d)
        Re = Rotation.from_matrix(np.stack([g, d, np.cross(g, d)], 1))
        return G, d, Re

    def _transit(self, obs, arm, G, d, Re):
        """Receiver's move to the pre-grasp pose (jaw tip .05 behind the grasp point): straight, or through the ring's via-point."""
        e = obs['eef_poses'][arm]; p0, r0 = e[:3], Rotation.from_quat(e[3:]); pre = G - d * .05 - EEF_OFFSET * d; out = []
        via = self.via.get('l' if arm == 1 else 'r')
        if via is not None:
            pv = pre - d * via if np.isscalar(via) else pre + np.asarray(via, float)   # scalar: back off along the jaw axis; vector: world offset
            out = interp(p0, r0, pv, Re, dp=.02, dr=np.deg2rad(6.)); p0, r0 = pv, Re
        return out + interp(p0, r0, pre, Re, dp=.02, dr=np.deg2rad(6.))

    def _load(self, arm, targets): self.seq = {'arm': arm, 'targets': targets, 'k': 0}; self.ph_seq = 0

    def _run(self, obs, tol_p=.004, tol_r=np.deg2rad(4.), lag_arm=None, lag_tol=.005, timeout=500):
        """Drive pt[arm] through the loaded eef targets; gate on measured tracking (and weld lag). Returns True when the last one is reached."""
        s = self.seq; arm = s['arm']; k = s['k']; tp, tr = s['targets'][min(k, len(s['targets']) - 1)]
        self.pt[arm] = (tp, tr)
        e = obs['eef_poses'][arm]; perr = float(np.linalg.norm(e[:3] - tp)); rerr = float((Rotation.from_quat(e[3:]).inv() * tr).magnitude())
        lag = 0. if lag_arm is None else self._grasp_dist_arm(obs, lag_arm) - self.rel[lag_arm]['d0']
        ok = perr < tol_p and rerr < tol_r and lag < lag_tol
        self.track_dbg = (round(perr, 4), round(float(np.degrees(rerr)), 1), round(lag, 4))
        self.ph_seq += 1
        if ok or self.ph_seq > timeout:
            if k >= len(s['targets']) - 1: return True
            s['k'] = k + 1; self.ph_seq = 0
        return False

    def _theta_poses(self, arm, th_list, lift=0.):
        out = []
        for th in th_list:
            Rn = needle_rot(th, *self.hwn); nc = self.C + np.array([0, 0, lift]); out.append(self._eef(arm, nc, Rn))
        return out

    # ---- main
    def __call__(self, obs):
        if self.phase not in self.V3:
            a = super().__call__(obs)
            if self.phase == 'transport': self._set('v3_rel')
            return a
        self.t += 1; self.ph_t += 1; ph = self.phase
        rc, ra = np.asarray(obs['ring_center']), np.asarray(obs['ring_axis'])
        if self.hwn is None:
            h, w, n, C = plane_frame(rc, ra); self.hwn = (h, w, n); self.C = C
        h, w, n = self.hwn; C = self.C
        a1 = np.zeros(5); a2 = np.zeros(5)
        a1[4] = -1.; a2[4] = 1.
        t1, t2 = obs['tool_tips']
        if ph == 'v3_rel':
            self._capture(obs, 0)
            nc, Rn = self._needle(obs); zc = rc[2] + .134
            R0 = needle_rot(TH0, h, w, n)
            poses = [(nc, Rn), (np.array([nc[0], nc[1], zc]), Rn), (np.array([C[0], C[1], zc]), R0), (C + np.array([0, 0, .06]), R0), (C, R0)]
            tg = []
            for (p0, r0), (p1, r1) in zip(poses[:-1], poses[1:]):
                for p, r in interp(p0, r0, p1, r1, dp=.015, dr=np.deg2rad(5.)): tg.append(self._eef(0, p, r))
            self._load(0, tg); self._set('v3_to_start')
        elif ph == 'v3_to_start':
            if self._run(obs, lag_arm=0): self._load(0, self._theta_poses(0, np.arange(TH0, TH1 + 1e-9, STEP_ANG))); self._set('v3_sweep1')
        elif ph == 'v3_sweep1':
            if self._run(obs, lag_arm=0): self.theta_now = TH1; self._set('v3_l_pre')
        elif ph in ('v3_l_pre', 'v3_l_adv'):
            G, d, Re = self._grasp_pose(obs, A_LEFT, dpol=D_LEFT)
            if ph == 'v3_l_pre' and self.ph_t == 1:
                self._load(1, self._transit(obs, 1, G, d, Re))
            if ph == 'v3_l_adv' and self.ph_t == 1:
                e = obs['eef_poses'][1]; self._load(1, interp(e[:3], Rotation.from_quat(e[3:]), G + d * GRIP_ADV - EEF_OFFSET * d, Re, dp=.01, dr=np.deg2rad(6.)))
            if self._run(obs, tol_p=.006 if ph == 'v3_l_pre' else .004, timeout=40):
                self._set('v3_l_adv' if ph == 'v3_l_pre' else 'v3_l_close')
        elif ph == 'v3_l_close':
            a2[4] = -1.
            if 1 in obs['welds'] and obs['jaw_touch'][1] and self.ph_t >= 4: self._set('v3_r_open')
            elif self.ph_t > 12:
                self.l_retry = getattr(self, 'l_retry', 0) + 1
                self._set('v3_l_adv' if self.l_retry <= 2 else 'v3fail')
        elif ph == 'v3_r_open':
            a1[4] = 1.; a2[4] = -1.
            if obs['holder'] == 1 and not obs['jaw_touch'][0]:
                self._capture(obs, 1); e = obs['eef_poses'][0]; d = Rotation.from_quat(e[3:]).apply([0, 1., 0])
                self._load(0, interp(e[:3], Rotation.from_quat(e[3:]), e[:3] - d * .10, Rotation.from_quat(e[3:]), dp=.02)); self._set('v3_r_wd')
            elif self.ph_t > 10: self._set('v3fail')
        elif ph == 'v3_r_wd':
            a1[4] = 1.; a2[4] = -1.
            if self._run(obs): self._load(1, self._theta_poses(1, np.arange(TH1, TH2 + 1e-9, STEP_ANG))); self._set('v3_pull'); self.pull_target_reached = False
        elif ph == 'v3_pull':
            a1[4] = 1.; a2[4] = -1.
            if self._run(obs, lag_arm=1): self.pull_target_reached = True; self._load(1, [self._eef(1, C + np.array([0, 0, z]), needle_rot(TH2, h, w, n)) for z in np.linspace(.02, LIFT_PRESENT, 5)]); self._set('v3_present')
        elif ph == 'v3_present':
            a1[4] = 1.; a2[4] = -1.
            if self._run(obs, lag_arm=1):
                # present the needle upright before handover 2: left tool rotates it to plane vertical, chord up, and carries it to UPRIGHT_P
                R0 = needle_rot(TH2, h, w, n); Rf = Rotation.from_matrix(np.stack([[np.cos(UPRIGHT_PHI), np.sin(UPRIGHT_PHI), 0.], [0, 0, -1.], np.cross([np.cos(UPRIGHT_PHI), np.sin(UPRIGHT_PHI), 0.], [0, 0, -1.])], 1))
                c0 = C + np.array([0, 0, LIFT_PRESENT]); tg = []
                for p, r in interp(c0, R0, UPRIGHT_P, Rf, dp=.012, dr=np.deg2rad(5.)): tg.append(self._eef(1, p, r))
                self._load(1, tg); self._set('v3_upright')
        elif ph == 'v3_upright':
            a1[4] = 1.; a2[4] = -1.
            if self._run(obs, lag_arm=1, tol_r=np.deg2rad(6.), lag_tol=.01): self._set('v3_r_pre')
        elif ph in ('v3_r_pre', 'v3_r_adv'):
            a1[4] = 1.; a2[4] = -1.
            G, d, Re = self._grasp_pose(obs, A_RIGHT, dpol=D_RIGHT2)
            if ph == 'v3_r_pre' and self.ph_t == 1:
                self._load(0, self._transit(obs, 0, G, d, Re))
            if ph == 'v3_r_adv' and self.ph_t == 1:
                e = obs['eef_poses'][0]; self._load(0, interp(e[:3], Rotation.from_quat(e[3:]), G + d * GRIP_ADV - EEF_OFFSET * d, Re, dp=.01, dr=np.deg2rad(6.)))
            if self._run(obs, tol_p=.006 if ph == 'v3_r_pre' else .004, timeout=40): self._set('v3_r_adv' if ph == 'v3_r_pre' else 'v3_r_close')
        elif ph == 'v3_r_close':
            a1[4] = -1.; a2[4] = -1.
            if 0 in obs['welds'] and obs['jaw_touch'][0] and self.ph_t >= 4: self._set('v3_l_open')
            elif self.ph_t > 12:
                self.r_retry = getattr(self, 'r_retry', 0) + 1
                self._set('v3_r_adv' if self.r_retry <= 2 else 'v3fail')     # retry: reopen and re-advance, at most twice
        elif ph == 'v3_l_open':
            a1[4] = -1.; a2[4] = 1.
            if obs['holder'] == 0 and not obs['jaw_touch'][1]:
                e = obs['eef_poses'][1]; d = Rotation.from_quat(e[3:]).apply([0, 1., 0]); self._capture(obs, 0)
                self._load(1, interp(e[:3], Rotation.from_quat(e[3:]), e[:3] - d * .08, Rotation.from_quat(e[3:]), dp=.02)); self._set('v3_l_wd')
            elif self.ph_t > 10: self._set('v3fail')
        elif ph == 'v3_l_wd':
            a1[4] = -1.; a2[4] = 1.
            if self._run(obs): self._set('v3_final'); self._final_plan(obs)
        elif ph == 'v3_final':
            a1[4] = -1.; a2[4] = 1.
            if self._run(obs, tol_p=.006, tol_r=np.deg2rad(10.), lag_arm=0, lag_tol=.02, timeout=25):
                chord = self._chord(obs); up = float(np.degrees(np.arccos(np.clip(chord[2], -1, 1))))
                self.final_iters = getattr(self, 'final_iters', 0) + 1
                if up > 4. and self.final_iters < 8: self._final_plan(obs)      # closed loop on the measured chord: re-aim from the measured needle pose
                else: self._set('v3_hold')
        elif ph == 'v3_hold':
            a1[4] = -1.; a2[4] = 1.; self._run(obs, tol_p=.006, tol_r=np.deg2rad(10.), lag_arm=0, lag_tol=.02)
        else:
            a1[4] = 1.; a2[4] = 1.
        self.log.append((self.t, ph))
        return np.r_[a1, a2]

    def _chord(self, obs):
        nc, Rn = self._needle(obs); c = Rn.apply(loc_pt(-90.)) - Rn.apply(loc_pt(90.)); return c / np.linalg.norm(c)

    def _final_plan(self, obs):
        """Rotate the held needle about its grasp point until the plane is vertical and the blunt->sharp chord points straight up."""
        nc, Rn = self._needle(obs); G = nc + Rn.apply(loc_pt(A_RIGHT))
        xl = Rn.apply([1., 0, 0]); xh = np.array([xl[0], xl[1], 0.]); xh = xh / np.linalg.norm(xh) if np.linalg.norm(xh) > 1e-6 else np.array([1., 0, 0])
        yf = np.array([0., 0., -1.]); zf = np.cross(xh, yf)
        Rf = Rotation.from_matrix(np.stack([xh, yf, zf], 1))
        rv = (Rf * Rn.inv()).as_rotvec(); n = max(1, int(np.ceil(np.linalg.norm(rv) / np.deg2rad(5.))))
        tg = []
        for k in range(1, n + 1):
            R = Rotation.from_rotvec(rv * k / n) * Rn; tg.append(self._eef(0, G - R.apply(loc_pt(A_RIGHT)), R))
        self._load(0, tg)
        self.final_info = {'turn_deg': float(np.degrees(np.linalg.norm(rv))), 'grasp_point': G.tolist()}

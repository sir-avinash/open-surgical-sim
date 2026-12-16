"""NeedleRings: pass the needle through the red-ball ring with tool 1, regrasp it beyond the ring with tool 2.

Built on NeedleRingsOracleEnv (needle_rings_oracle.py); the source-fidelity port is untouched.
The red ball (scene sphere, source id 3) is KEPT: it marks the target ring and the oracle routes the
needle through the ring nearest to it (observation key 'goal_marker').

Needle (needle_40mm x2.1): open semicircle of radius R=.042 in the plane of the waypoint_0 frame (arc centre),
arc parameter a in [-90,90]: P(a)=R(-cos a, sin a) -> local phi=180-a. a=+90 (local +y) is the flat-cut BLUNT end,
a=-90 (local -y) is the SHARP tip (same convention as needle_regrasp_blunt_tipup.py).

Rules enforced by the oracle (and measured by `measure()`):
  * tool 1 grasps in the blunt region (a >= 30 deg) and never the tip half; the sharp tip leads through the ring, so it
    always points away from the holding jaw;
  * tool 2 grasps beyond the ring (opposite side of the ring plane from the blunt end), in the blunt region (a >= 30 deg),
    at a different spot than tool 1;
  * tool 1 opens only after both jaws of tool 2 touch the wire, then withdraws (up, then away).
"""
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.rendering.needle_rings import NeedleRingsView
from vantage.tasks.needle_rings_oracle import (NeedleRingsOracleEnv, NEEDLE_R, WIRE_R, RING_HOLE_R, RING_CENTER_LOCAL,
                                                          needle_arc_points, ring_passage, wrap)
import newton

BLUNT_MIN_A = 30.
A1, A2 = 88., 33.          # arc parameters of the tool 1 / tool 2 grasps (deg), both in the blunt region
A_CROSS = 60.5              # arc parameter at the ring plane at the end of the pass (both grasps sit 27.5 deg of arc, about 2 cm, from the ring plane)
BETA0 = np.deg2rad(35.)
BETA_STEP = np.deg2rad(8.)
GRASP_DIST_MAX = .03
HOLD_STEPS = 5
TIP_UP_MAX_DEG = 10.
STEADY_MAX = .004
RING_THICK = .0068
RING_OUTER_R = .0201
VISUAL_WIRE_FACTOR = 3.0   # visual-only needle radius multiplier in the rendered scene
RING_IDS = {7: (2.7, -.2), 8: (2.7, 0.), 9: (2.7, .2), 10: (2.93, -.2), 11: (2.93, 0.), 12: (2.93, .2)}


def arc_points_R(center, rot, n=181):
    """Needle centreline (n,3) from the arc-centre position and the full needle rotation (not just yaw)."""
    phi = np.linspace(np.pi / 2, 3 * np.pi / 2, n)
    return np.asarray(center) + rot.apply(np.c_[NEEDLE_R * np.cos(phi), NEEDLE_R * np.sin(phi), np.zeros(n)])


def arc_local_xy(a_deg, r=NEEDLE_R):
    phi = np.deg2rad(180. - a_deg)
    return r * np.array([np.cos(phi), np.sin(phi)])


class NeedleRingsRegraspView(NeedleRingsView):
    """Standard rings view (red ball kept) with the needle's visual tube thickened; collision geometry untouched."""
    needle_ids = (13,)

    def post_materials(self, surface=None):
        model = self.env.robot.model
        bodies = model.shape_body.numpy()
        needle = set(self.env.source_bodies[13].values())
        k = VISUAL_WIRE_FACTOR
        from pxr import UsdGeom, Vt
        for shape, path in self.scene.shape_paths.items():
            if int(bodies[shape]) not in needle: continue
            prim = self.stage.GetPrimAtPath(path)
            attr = UsdGeom.Mesh(prim).GetPointsAttr()
            if prim.GetCustomDataByKey('thickened'): continue
            pts = np.asarray(attr.Get(), float)
            ring = np.linalg.norm(pts[:, :2], axis=1)
            if ring.max() < NEEDLE_R * .5: continue                    # not the needle tube (e.g. a waypoint link)
            # shape-local frame is the needle URDF frame (centre at origin, plane z=0): inflate about the centreline circle
            centre = np.c_[NEEDLE_R * pts[:, :2] / np.maximum(ring[:, None], 1e-9), np.zeros(len(pts))]
            new = centre + k * (pts - centre)
            attr.Set(Vt.Vec3fArray([tuple(map(float, p)) for p in new]))
            prim.SetCustomDataByKey('thickened', True)


from surgical_sim.envs.needle_rings import NeedleRingsAttachment


class StrongGraspAttachment(NeedleRingsAttachment):
    """Same lifecycle as the source attachment; weld force cap raised so the held needle does not creep when turned upright."""
    MAX_FORCE = 80.


class NeedleRingsRegrasp(NeedleRingsOracleEnv):
    ATTACHMENT_CLASS = StrongGraspAttachment
    require_tip_up = False      # True scores the end pose 'chord within TIP_UP_MAX_DEG of +z'; the upright turn did NOT work (see docs), so default False
    upright_turn = False        # True enables the experimental turn phases of the oracle

    def __init__(self, seed=None, *, max_episode_steps=220):
        self.events = []
        super().__init__(seed, max_episode_steps=max_episode_steps)

    # ---- target ring: the one the red ball marks
    def target_ring_id(self):
        g = np.asarray(self.goal)[:2]
        return min(RING_IDS, key=lambda i: np.linalg.norm(np.asarray(RING_IDS[i]) - g))

    def ring_geometry(self, source_id=None):
        return super().ring_geometry(self.target_ring_id() if source_id is None else source_id)

    # ---- penetration meter: MuJoCo/Warp contact rows at every physics substep
    def _hook_meter(self):
        mc = self.robot.motor_controller
        names = {i: n.split('/')[-1] for i, n in enumerate(self.robot.model.body_label)}
        sid = {}
        for s, bodies in self.source_bodies.items():
            for b in bodies.values(): sid[b] = s
        def cat(b):
            n = names[b]
            if n.startswith('psm_'): return 'tool1'
            if n.startswith('psm2_') : return 'tool2'
            if n.startswith('ecm'): return 'ecm'
            s = sid.get(b)
            if s == 13: return 'needle'
            if s in RING_IDS: return 'ring'
            if s in (0, 2, 6): return 'table'
            return 'other'
        # source_bodies re-keys psm2_* as psm_* for ids 1/4: build categories directly from labels first
        self._cat = {b: cat(b) for b in names}
        for b, n in names.items():
            if 'psm2_' in n.split('/')[-1][:5]: self._cat[b] = 'tool2'
        self.pen = {}
        orig = self.robot.step
        def wrapped(*a, **k):
            r = orig(*a, **k); self._tick(mc); return r
        self.robot.step = wrapped

    def _tick(self, mc):
        data, model = mc.data, mc.model
        for c in data.contact:
            if c.dist >= 0: continue
            a, b = (int(mc.body_map[model.geom_bodyid[g]]) for g in c.geom)
            ca, cb = self._cat.get(a, '?'), self._cat.get(b, '?')
            key = '-'.join(sorted((ca, cb)))
            d = -float(c.dist)
            row = self.pen.setdefault(key, {'max_depth': 0., 'ticks': 0})
            row['ticks'] += 1
            if d > row['max_depth']: row['max_depth'] = d; row['at'] = [self.elapsed_steps, getattr(getattr(self, '_oracle', None), 'phase', None)]
            row.setdefault('phases', {}); ph = getattr(getattr(self, '_oracle', None), 'phase', None); row['phases'][ph] = row['phases'].get(ph, 0) + 1

    # ---- full-pose command for one arm (used for the final upright turn); other arms keep the stock yaw-mode action
    pose_override = None

    def command_action(self, action):
        from surgical_sim.robots.source_ik import psm_source_ik
        from surgical_sim.tasks.needle_rings import action_targets
        action = np.asarray(action, dtype=float)
        if action.shape != (10,) or not np.isfinite(action).all(): raise ValueError('Expected finite action (10,)')
        poses = [self.robot.link_pose(prefix + '_tool_yaw_link') for prefix in ('psm', 'psm2')]
        targets = action_targets([pose[:3] for pose in poses], [Rotation.from_quat(pose[3:]).as_euler('xyz') for pose in poses],
                                 np.clip(action, -1, 1), self.workspace, self.locked_angles)
        commands = {}; results = []; measured = self.robot.measured_joints(); override = self.pose_override or {}
        for arm, (position, angles, jaw) in enumerate(targets):
            target = np.eye(4); target[:3, 3] = position; target[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
            if arm in override:
                target[:3, 3] = override[arm][0]; target[:3, :3] = override[arm][1].as_matrix()
            initial = [measured[name] for name in self._names(dict.fromkeys(self.ACTIVE), arm)]
            result = psm_source_ik(self.kinematics[arm], 'psm_tool_yaw_link', target, self.ACTIVE, initial)
            commands.update(self._names(result['positions'], arm))
            commands.update(self._names({'psm_tool_gripper1_joint': -jaw / 2}, arm)); results.append(result)
        self.ik_residual = [float(r.get('position_error', 0.)) if isinstance(r, dict) else 0. for r in results]
        self.robot.command(commands, check_limits=False)
        return results

    # ---- geometry from simulator state
    def gap_angle(self, arm):
        """Horizontal angle (mod pi) of the jaw gap axis, measured from the two jaw collision boxes."""
        if not hasattr(self, '_jawshapes'):
            m = self.robot.model; sb = m.shape_body.numpy(); fl = m.shape_flags.numpy()
            self._jawshapes = {}
            for arm_ in (0, 1):
                pre = ('psm', 'psm2')[arm_]
                ids = [self.robot.bodies[f'{pre}_tool_gripper{j}_link'] for j in (1, 2)]
                self._jawshapes[arm_] = [next(i for i in range(len(sb)) if sb[i] == b and fl[i] & newton.ShapeFlags.COLLIDE_SHAPES and
                                              int(m.shape_type.numpy()[i]) == int(newton.GeoType.BOX)) for b in ids]
        m = self.robot.model; q = self.robot.state.body_q.numpy(); sb = m.shape_body.numpy(); st = m.shape_transform.numpy()
        c = []
        for i in self._jawshapes[arm]:
            b = q[sb[i]]; c.append(b[:3] + Rotation.from_quat(b[3:]).apply(st[i][:3]))
        d = c[0] - c[1]
        return float(np.arctan2(d[1], d[0]) % np.pi)

    def needle_Rot(self):
        return Rotation.from_quat(self._needle_pose('waypoint_0')[3:])

    def passage(self):
        c, _ = self.needle_frame(); rc, ra = self.ring_geometry()
        return ring_passage(arc_points_R(c, self.needle_Rot()), rc, ra)

    def jaw_touch(self, arm):
        t = self.object_contacts(arm)
        return bool(len(t[0]) and len(t[1]))

    def holder(self):
        a = self.attachment
        return int(a.activated) if (a.constraint_id is not None and a.activated >= 0) else -1

    def _get_obs(self):
        obs = super()._get_obs()
        o = obs['observation']
        obs.update({
            'goal_marker': np.asarray(self.goal, float),
            'tool_tips': np.array([self.robot.link_pose(p + '_tool_tip_link')[:3] for p in ('psm', 'psm2')], float),
            'tool_yaws': np.array([o[5], o[12]], float), 'gap_angles': np.array([self.gap_angle(0), self.gap_angle(1)]),
            'jaw_touch': [self.jaw_touch(0), self.jaw_touch(1)], 'holder': self.holder(),
            'eef_poses': [self.robot.link_pose(p + '_tool_yaw_link').astype(float) for p in ('psm', 'psm2')],
            'needle_quat': self._needle_pose('waypoint_0')[3:].astype(float)})
        return obs

    def grasp_arc(self, arm):
        """(arc parameter a of the centreline point nearest the jaw tip in deg, distance)."""
        c, yaw = self.needle_frame()
        a = np.linspace(-90., 90., 361)
        phi = np.deg2rad(180. - a)
        loc = NEEDLE_R * np.c_[np.cos(phi), np.sin(phi), np.zeros(len(a))]
        pts = c + loc @ self.needle_Rot().as_matrix().T
        tip = self.robot.link_pose(('psm', 'psm2')[arm] + '_tool_tip_link')[:3]
        d = np.linalg.norm(pts - tip, axis=1); i = int(d.argmin())
        return float(a[i]), float(d[i]), pts

    def measure(self):
        """Compliance record at the current state (sharp-end direction vs each holding jaw, tip-up angle, ring side)."""
        c, yaw = self.needle_frame(); R = self.needle_Rot()
        pt = lambda a: c + R.apply(np.r_[arc_local_xy(a), 0.])
        blunt, sharp = pt(90.), pt(-90.)
        chord = sharp - blunt; chord /= np.linalg.norm(chord)
        ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
        rc, ra = self.ring_geometry()
        side = lambda p: float((p - rc) @ ra)
        rows = []
        for arm in range(2):
            a, d, _ = self.grasp_arc(arm); tip = self.robot.link_pose(('psm', 'psm2')[arm] + '_tool_tip_link')[:3]
            q = self.robot.link_pose(('psm', 'psm2')[arm] + '_tool_yaw_link'); jaw_axis = Rotation.from_quat(q[3:]).apply([0, 1., 0])
            gp = pts_at = None
            rows.append({'arc_a_deg': a, 'dist': d, 'holds': self.holder() == arm, 'end': 'blunt' if a >= BLUNT_MIN_A else ('tip' if a <= -BLUNT_MIN_A else 'middle'),
                         'sharp_vs_jaw_to_sharp_deg': ang(chord, sharp - tip), 'chord_vs_jaw_axis_deg': ang(chord, jaw_axis)})
        return {'tip_up_deg': ang(chord, np.array([0., 0., 1.])), 'chord': chord.tolist(), 'blunt_side': side(blunt), 'sharp_side': side(sharp), 'arms': rows}

    def step(self, action):
        obs, reward, done, info = super(NeedleRingsOracleEnv, self).step(action)   # NeedleRings.step
        obs = self._get_obs()
        passed, detail = self.passage()
        m = self.measure(); a1, a2 = m['arms']
        step = self.elapsed_steps
        if obs['jaw_touch'][1] and self._first_tool2_touch is None and obs['holder'] == 0: self._first_tool2_touch = step
        if obs['holder'] == 1 and not any(e['event'] == 'tool2_holds' for e in self.events): self.events.append({'event': 'tool2_holds', 'step': step})
        if self._prev_holder == 0 and obs['holder'] != 0 and not any(e['event'] == 'tool1_release' for e in self.events):
            self.events.append({'event': 'tool1_release', 'step': step, 'tool2_both_jaws_touching_before_release_step': bool(self._prev_jt2), 'tool2_both_jaws_touching_after_release_step': bool(obs['jaw_touch'][1])})
        self._prev_holder = obs['holder']; self._prev_jt2 = bool(obs['jaw_touch'][1])
        gp_side = None
        _, _, pts = self.grasp_arc(1)
        rc, ra = self.ring_geometry()
        far = (np.sign(((pts[int(np.argmin(np.linalg.norm(pts - self.robot.link_pose('psm2_tool_tip_link')[:3], axis=1)))] - rc) @ ra)) !=
               np.sign(m['blunt_side']))
        c = self.needle_frame()[0]; steady = self._prev_c is not None and float(np.linalg.norm(c - self._prev_c)) < STEADY_MAX; self._prev_c = c
        released_ok = any(e['event'] == 'tool1_release' and e['tool2_both_jaws_touching_before_release_step'] for e in self.events)
        ok = (obs['holder'] == 1 and obs['jaw_touch'][1] and not obs['jaw_touch'][0] and passed and a2['arc_a_deg'] >= BLUNT_MIN_A
              and a2['dist'] <= GRASP_DIST_MAX and bool(far) and released_ok and steady)
        parts = {'holder1': obs['holder'] == 1, 'jaws2': bool(obs['jaw_touch'][1]), 'no_jaw1': not obs['jaw_touch'][0], 'passed': bool(passed),
                 'blunt_region': a2['arc_a_deg'] >= BLUNT_MIN_A, 'near': a2['dist'] <= GRASP_DIST_MAX, 'far': bool(far), 'ordered': bool(released_ok), 'steady': bool(steady)}
        regrasp_ok = ok
        if self.require_tip_up: ok = ok and m['tip_up_deg'] <= TIP_UP_MAX_DEG
        self._hold = self._hold + 1 if ok else 0
        info.update({'parts': parts, 'regrasp_predicate_now': bool(regrasp_ok), 'ring_passed': passed, 'ring_detail': detail, 'predicate_now': bool(ok), 'tip_up_deg': m['tip_up_deg'],
                     'is_success': float(self._hold >= HOLD_STEPS)})
        self._m = m; self._track(obs, m, passed, info)
        return obs, reward, done, info

    # ---- per-episode compliance record
    def _init_track(self):
        self.track = {'holding': {0: [], 1: []}, 'needle_ring_slab_depth': 0., 'needle_ring_min_hole_margin': np.inf, 'first_passed': None,
                      'first_predicate': None, 'first_success': None, 'tip_up_min': 180., 'ik_residual_max': 0., 'phases': {}}

    def _track(self, obs, m, passed, info):
        t = self.track; step = self.elapsed_steps
        for arm in (0, 1):
            if obs['holder'] == arm:
                a = m['arms'][arm]
                t['holding'][arm].append((step, a['arc_a_deg'], a['sharp_vs_jaw_to_sharp_deg'], a['chord_vs_jaw_axis_deg'], a['dist']))
        if passed and t['first_passed'] is None: t['first_passed'] = step
        if info['regrasp_predicate_now'] and t['first_predicate'] is None: t['first_predicate'] = step
        if info['is_success'] and t['first_success'] is None: t['first_success'] = step
        t['tip_up_min'] = min(t['tip_up_min'], m['tip_up_deg'])
        t['ik_residual_max'] = max(t['ik_residual_max'], max(getattr(self, 'ik_residual', [0.])))
        t['phases'].setdefault(self._oracle.phase, step)
        # analytic needle-vs-ring penetration: any centreline point inside the ring slab must lie within the opening
        c, yaw = self.needle_frame(); rc, ra = self.ring_geometry()
        pts = arc_points_R(c, self.needle_Rot()); rel = pts - rc; s_ = rel @ ra; rho = np.linalg.norm(rel - np.outer(s_, ra), axis=1)
        inslab = (np.abs(s_) < RING_THICK / 2 + WIRE_R) & (rho < RING_OUTER_R + WIRE_R)   # only wire points inside the ring body's footprint
        if inslab.any():
            t['needle_ring_slab_depth'] = max(t['needle_ring_slab_depth'], float(np.max(rho[inslab] + WIRE_R - RING_HOLE_R)))
            t['needle_ring_min_hole_margin'] = min(t['needle_ring_min_hole_margin'], float(np.min(RING_HOLE_R - WIRE_R - rho[inslab])))

    def episode_report(self):
        t = self.track; out = {'first_passed_step': t['first_passed'], 'first_regrasp_predicate_step': t['first_predicate'], 'first_success_step': t['first_success'],
                               'final': self._m, 'min_tip_up_deg': t['tip_up_min'], 'phase_first_step': t['phases'], 'ik_residual_max': t['ik_residual_max'],
                               'needle_ring_penetration_analytic_sim': max(0., t['needle_ring_slab_depth']),
                               'needle_ring_min_hole_margin_sim': None if not np.isfinite(t['needle_ring_min_hole_margin']) else t['needle_ring_min_hole_margin'],
                               'penetration_contact_sim': self.pen, 'penetration_note': 'MuJoCo-Warp contact depth (sim units, SI = sim/5) sampled at every physics substep; ring analytic = centreline radius vs opening within the ring slab',
                               'events': self.events, 'oracle_phase': self._oracle.phase, 'oracle_retries': self._oracle.retries,
                               'target_ring': self.target_ring_id(), 'initial_needle': None}
        for arm in (0, 1):
            h = np.array(t['holding'][arm])
            out[f'tool{arm + 1}'] = None if not len(h) else {
                'steps_holding': len(h), 'arc_a_deg_range': [float(h[:, 1].min()), float(h[:, 1].max())],
                'blunt_only': bool((h[:, 1] >= BLUNT_MIN_A).all()),
                'sharp_vs_jaw_to_sharp_deg_range': [float(h[:, 2].min()), float(h[:, 2].max())],
                'sharp_away_fraction(<=90deg)': float((h[:, 2] <= 90.).mean()),
                'chord_vs_jaw_axis_deg_range': [float(h[:, 3].min()), float(h[:, 3].max())], 'grasp_dist_max': float(h[:, 4].max())}
        return out

    def record_step(self, step, obs, info): pass

    def reset(self, seed=None):
        self.events = []; self._hold = 0; self._prev_c = None; self._first_tool2_touch = None; self._prev_holder = -1; self._prev_jt2 = False; self.pose_override = None
        NeedleRingsOracleEnv.reset(self, seed)
        self._init_track(); self._m = self.measure()
        self._hook_meter()
        self._oracle = NeedleRingsRegraspOracle()
        return self._get_obs()

    def get_oracle_action(self, obs):
        self._oracle.upright_turn = self.upright_turn
        a = self._oracle(obs)
        self.pose_override = getattr(self._oracle, 'pose_target', None)
        return a


class NeedleRingsRegraspOracle:
    """State machine (reads only the observation). See module docstring for the rules it implements."""
    upright_turn = False
    SP, SY = .05, np.deg2rad(20.)
    CLEAR = .06

    def __init__(self):
        self.phase = 'approach'; self.t = 0; self.plan = None; self.grasp = None; self.beta = None; self.tc = 0
        self.retries = 0; self.ph_t = 0; self.log = []

    def _set(self, phase):
        self.phase = phase; self.ph_t = 0

    def _plan(self, obs):
        rc, ra = np.asarray(obs['ring_center']), np.asarray(obs['ring_axis'])
        R = float(obs['needle_radius']); perp = np.array([-ra[1], ra[0], 0.]); perp /= np.linalg.norm(perp)
        betas = np.linspace(-BETA0, np.deg2rad(90. + A_CROSS), 40); best = None
        for side in (1, -1):
            nh = side * perp; C = rc + R * nh; C[2] = rc[2]
            a_p = np.arctan2(-nh[1], -nh[0])
            yaw = a_p + betas - 1.5 * np.pi
            p1 = C[None, :2] + R * np.c_[np.cos(yaw + np.deg2rad(180 - A1)), np.sin(yaw + np.deg2rad(180 - A1))]
            p2 = C[None, :2] + R * np.c_[np.cos(yaw + np.deg2rad(180 - A2)), np.sin(yaw + np.deg2rad(180 - A2))]
            m1 = min(p1[:, 1].min() + .015, 2.95 - p1[:, 0].max(), p1[:, 0].min() - 2.52)
            m2 = min(.018 - p2[-1, 1], 2.95 - p2[-1, 0], p2[-1, 0] - 2.52)
            clear = min(np.linalg.norm(p1 - rc[:2], axis=1).min(), np.linalg.norm(p2[-1] - rc[:2])) - .03
            score = min(m1, m2, clear)
            if best is None or score > best[0]: best = (score, side, C, a_p)
        return {'score': best[0], 'side': best[1], 'C': best[2], 'a_p': best[3], 'rc': rc}

    pose_target = None

    def _grasp_dist(self, obs):
        R = float(obs['needle_radius']); nr = Rotation.from_quat(obs['needle_quat'])
        phi = np.deg2rad(np.linspace(90., 270., 361)); loc = R * np.c_[np.cos(phi), np.sin(phi), np.zeros(len(phi))]
        pts = np.asarray(obs['needle_center']) + nr.apply(loc)
        return float(np.linalg.norm(pts - obs['tool_tips'][1], axis=1).min())

    def _turn_plan(self, obs):
        """Rotate the held needle rigidly about the wire's crossing point in the ring opening so the sharp end points up.

        Final needle frame: local x (the direction the arc opens) -> h, local y (blunt -> sharp is -y) -> -z, with h the ring
        axis direction pointing from the far side back to the near side. The wire keeps crossing the opening at the pivot,
        its tangent tilting by (90 - a_c) deg, well inside the opening's tolerance. Tool 2 follows the same rigid motion.
        """
        R = float(obs['needle_radius']); nr = Rotation.from_quat(obs['needle_quat'])
        rc, ra = np.asarray(obs['ring_center']), np.asarray(obs['ring_axis'])
        phi = np.deg2rad(np.linspace(90., 270., 361)); loc = R * np.c_[np.cos(phi), np.sin(phi), np.zeros(len(phi))]
        pts = np.asarray(obs['needle_center']) + nr.apply(loc)
        sd = (pts - rc) @ ra; idx = [i for i in range(len(sd) - 1) if sd[i] * sd[i + 1] < 0]
        cands = []
        for i in idx:
            t = sd[i] / (sd[i] - sd[i + 1]); x = pts[i] + t * (pts[i + 1] - pts[i]); cands.append((np.linalg.norm(x - rc), x))
        self.pivot = min(cands, key=lambda c: c[0])[1]
        tip2 = obs['tool_tips'][1]; f = ra if (tip2 - rc) @ ra > 0 else -ra   # f: ring-axis direction toward the far side (tool 2's side)
        z = np.array([0., 0., 1.])
        sharp = pts[-1]; blunt = pts[0]; c0 = (sharp - blunt) / np.linalg.norm(sharp - blunt)
        # stage A: rotate about the ring axis through the pivot (the wire stays centred in the opening, tangent along the axis)
        # until the needle plane is vertical with the sharp end up; stage B: tilt in that vertical plane about its horizontal normal
        # through the pivot until the blunt->sharp chord is vertical (wire tangent tilts by 90 - a_c deg in the opening).
        best = max((Rotation.from_rotvec(ra * sg * np.pi / 2) for sg in (1, -1)), key=lambda q: (q.apply(c0))[2])
        cA = best.apply(c0); nB = np.cross(cA, z); nB /= np.linalg.norm(nB)
        thB = float(np.arccos(np.clip(cA @ z, -1, 1)))
        qB = max((Rotation.from_rotvec(nB * sg * thB) for sg in (1, -1)), key=lambda q: (q.apply(cA))[2])
        self.stages = [(best.as_rotvec(), None), (qB.as_rotvec(), best)]
        self.turn_deg = float(np.degrees(np.linalg.norm(best.as_rotvec()) + thB))
        self.e0 = obs['eef_poses'][1].copy(); self.n_turn = int(np.ceil(np.degrees(np.linalg.norm(best.as_rotvec())) / 4.) + np.ceil(np.degrees(thB) / 4.))
        self.nA = int(np.ceil(np.degrees(np.linalg.norm(best.as_rotvec())) / 4.)); self.k_turn = 0; self.d0 = self._grasp_dist(obs)
        self.turn_info = {'pivot': self.pivot.tolist(), 'stage_A_deg': float(np.degrees(np.linalg.norm(best.as_rotvec()))), 'stage_B_deg': float(np.degrees(thB))}
        self.pose_target = {1: (self.e0[:3].copy(), Rotation.from_quat(self.e0[3:]))}

    def _turn_target(self):
        k = self.k_turn
        if k <= self.nA:
            q = Rotation.from_rotvec(self.stages[0][0] * (k / self.nA))
        else:
            q = Rotation.from_rotvec(self.stages[1][0] * ((k - self.nA) / (self.n_turn - self.nA))) * self.stages[1][1]
        self.pose_target = {1: (self.pivot + q.apply(self.e0[:3] - self.pivot), q * Rotation.from_quat(self.e0[3:]))}

    def _pose_at(self, beta):
        p = self.plan; yaw = p['a_p'] + beta - 1.5 * np.pi
        g = self.g1_local; c, s = np.cos(yaw), np.sin(yaw)
        return p['C'][:2] + np.array([c * g[0] - s * g[1], s * g[0] + c * g[1]]), yaw

    @staticmethod
    def _half(x): return (x + np.pi / 2) % np.pi - np.pi / 2

    def _servo(self, obs, arm, xy, z, yaw=None, jaw=1., gap_target=None, zgain=1.):
        tip = obs['tool_tips'][arm]
        e = np.r_[np.asarray(xy) - tip[:2], z - tip[2]]
        v = e / self.SP; v[2] *= zgain; m = np.abs(v).max()
        if m > 1: v = v / m
        if gap_target is not None:   # align the jaw gap axis (mod pi) with gap_target
            ey = self._half(gap_target - obs['gap_angles'][arm])
        else:
            ey = wrap(yaw - obs['tool_yaws'][arm]) if yaw is not None else 0.
        a = np.zeros(5); a[:3] = v; a[3] = np.clip(ey / self.SY, -1, 1); a[4] = jaw
        return a, float(np.linalg.norm(e[:2])), float(abs(e[2])), float(abs(ey))

    def __call__(self, obs):
        self.t += 1; self.ph_t += 1
        R = float(obs['needle_radius'])
        if self.plan is None: self.plan = self._plan(obs)
        nc, ny = np.asarray(obs['needle_center']), float(obs['needle_yaw'])
        rcz = self.plan['rc'][2]
        def pt(a, c=nc, y=ny):
            ph = np.deg2rad(180. - a); loc = R * np.array([np.cos(ph), np.sin(ph)]); cs, sn = np.cos(y), np.sin(y)
            return c[:2] + np.array([cs * loc[0] - sn * loc[1], sn * loc[0] + cs * loc[1]]), y + ph
        a1 = np.zeros(5); a1[4] = 1.; a2 = np.zeros(5); a2[4] = 1.
        ph = self.phase; wz = nc[2]; dz = None
        t1, t2 = obs['tool_tips'][0], obs['tool_tips'][1]
        if ph in ('approach', 'descend', 'close', 'regrasp'):
            g, rad = pt(A1)
            far = np.linalg.norm(np.asarray(t1[:2]) - g) > .03
            # travel above the ring tops (ring top = hole centre + outer radius) until over the needle, then come down
            z = (rcz + RING_OUTER_R + .045 if far else wz + .05) if ph in ('approach', 'regrasp') else wz - .002
            a1, exy, ez, ey = self._servo(obs, 0, g, z, jaw=-1. if ph == 'close' else 1., gap_target=rad)
            if ph == 'approach' and exy < .003 and ey < np.deg2rad(3) and ez < .006: self._set('descend')
            elif ph == 'descend' and ez < .003 and exy < .004: self._set('close')
            elif ph == 'close':
                a1[:3] = 0; a1[3] = 0
                if obs['holder'] == 0:
                    d = t1[:2] - nc[:2]; cs, sn = np.cos(-ny), np.sin(-ny)
                    self.g1_local = np.array([cs * d[0] - sn * d[1], sn * d[0] + cs * d[1]])
                    self.dz1 = nc[2] - t1[2]; self._set('lift')
                elif self.ph_t > 6:
                    self.retries += 1; self._set('regrasp' if self.retries < 3 else 'fail')
            elif ph == 'regrasp' and ez < .006: self._set('approach')
        elif ph == 'lift':
            tz = rcz - self.dz1 + self.CLEAR
            a1, exy, ez, ey = self._servo(obs, 0, t1[:2], tz, yaw=obs['tool_yaws'][0], jaw=-1.)
            if ez < .006: self._set('transport')
        elif ph in ('transport', 'lower', 'sweep'):
            beta = -BETA0 if ph != 'sweep' else self.beta
            xy, yaw = self._pose_at(beta)
            tz = rcz - self.dz1 + (self.CLEAR if ph == 'transport' else 0.)
            a1, exy, ez, ey = self._servo(obs, 0, xy, tz, yaw=obs['tool_yaws'][0] + wrap(yaw - ny), jaw=-1.)
            if ph == 'transport' and exy < .004 and ey < np.deg2rad(3): self._set('lower')
            elif ph == 'lower' and ez < .003 and exy < .004 and ey < np.deg2rad(3): self._set('sweep'); self.beta = -BETA0
            elif ph == 'sweep':
                end = np.deg2rad(90. + A_CROSS)
                if exy < .004 and ey < np.deg2rad(4): self.beta = min(self.beta + BETA_STEP, end)
                if self.beta >= end and exy < .004 and ey < np.deg2rad(3) and ez < .004: self._set('t2_approach')
        elif ph.startswith('t2_') or ph.startswith('t1_'):
            # tool 1 holds the pose reached at the end of the sweep until it is told to open
            xy, yaw = self._pose_at(np.deg2rad(90. + A_CROSS))
            if ph.startswith('t2_'):
                a1, *_ = self._servo(obs, 0, t1[:2], t1[2], yaw=obs['tool_yaws'][0], jaw=-1.); a1[:4] = 0
            g2, rad2 = pt(A2)
            if ph == 't2_approach':
                a2, exy, ez, ey = self._servo(obs, 1, g2, wz + .06, jaw=1., gap_target=rad2)
                if exy < .003 and ey < np.deg2rad(3) and ez < .008: self._set('t2_descend')
            elif ph == 't2_descend':
                a2, exy, ez, ey = self._servo(obs, 1, g2, wz - .008, jaw=1., gap_target=rad2, zgain=1.2)
                if ez < .004 and exy < .004: self._set("t2_close")
            elif ph == 't2_close':
                a2, *_ = self._servo(obs, 1, g2, wz - .008, jaw=-1., gap_target=rad2, zgain=1.2); a2[3] = 0
                if obs['jaw_touch'][1] and self.ph_t >= 2: self._set('t1_open')
                elif self.ph_t > 8: self.retries += 1; self._set('t2_reopen' if self.retries < 4 else 'fail')
            elif ph == 't2_reopen':
                a2, exy, ez, ey = self._servo(obs, 1, g2, wz + .02, jaw=1., gap_target=rad2)
                if ez < .006: self._set('t2_descend')
            elif ph == 't1_open':
                a2 = np.zeros(5); a2[4] = -1.
                a1 = np.zeros(5); a1[4] = 1.      # tool 1 opens only now: both jaws of tool 2 touch the wire
                if obs['holder'] == 1 and not obs['jaw_touch'][0]: self._set('t1_withdraw_up')
                elif self.ph_t > 8 and obs['holder'] != 1: self._set('fail')
            elif ph.startswith('t1_withdraw'):
                a2 = np.zeros(5); a2[4] = -1.
                if ph == 't1_withdraw_up':
                    a1, exy, ez, ey = self._servo(obs, 0, t1[:2], rcz - self.dz1 + self.CLEAR + .02, yaw=obs['tool_yaws'][0], jaw=1.)
                    if ez < .008: self._set('t1_withdraw_away')
                else:
                    away = t1[:2] + (t1[:2] - self.plan['rc'][:2]) / max(np.linalg.norm(t1[:2] - self.plan['rc'][:2]), 1e-6) * .05
                    a1, exy, ez, ey = self._servo(obs, 0, away, rcz - self.dz1 + self.CLEAR + .02, yaw=obs['tool_yaws'][0], jaw=1.)
                    if exy < .01 or self.ph_t > 6: self._set('turn_init' if self.upright_turn else 'hold')
        elif ph in ('turn_init', 'turn', 'hold'):
            a2 = np.zeros(5); a2[4] = -1.; a1 = np.zeros(5); a1[4] = 1.
            if ph == 'turn_init':
                self._turn_plan(obs); self._set('turn')
            elif ph == 'turn':
                e = obs['eef_poses'][1]; tp, tr = self.pose_target[1]
                perr = float(np.linalg.norm(e[:3] - tp)); rerr = float((Rotation.from_quat(e[3:]).inv() * tr).magnitude())
                lag = self._grasp_dist(obs) - self.d0       # how far the (compliant) weld lets the wire slide away from the jaw tip
                tracked = perr < .005 and rerr < np.deg2rad(4.) and lag < .004
                if tracked or self.ph_t > 400:
                    if self.k_turn >= self.n_turn: self._set('hold')
                    else: self.k_turn += 1; self._turn_target()
        else:
            a2[4] = 1.
        self.log.append((self.t, ph))
        return np.r_[a1, a2]

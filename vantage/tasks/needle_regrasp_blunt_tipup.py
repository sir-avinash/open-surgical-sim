"""NeedleRegrasp variant: blunt-end grasps only, sharp tip up, no target ball.

Built on NeedleRegraspOriented (world turned so the tools point away from the camera); the stock
task and the oriented variant are untouched.

Needle geometry (needle_40mm, mesh checked by cross-section): a 180 degree arc of radius R=20 mm
in the local xy plane, centre c=(12.7, 0) mm in baseLink. Arc parameter a in [-90, +90] deg,
P(a) = c + R(-cos a, sin a). The +y end (a=+90) is the flat-cut BLUNT end, the -y end (a=-90) tapers
to a point (single apex vertex, 2.7 mm taper): the SHARP TIP. Both ends leave the arc in local +x
(the arc opens toward +x), so the tip direction is local +x.

Conventions (identical for both tools, all in needle_arc_angle terms):
  blunt-end region = arc parameter a >= 30 deg (within 60 deg of arc, one third of the 180 deg arc, of the blunt end)
  grasp point      = needle centreline point nearest the jaw tip link
  tip direction t  = unit local +x of the needle (outward tangent at the sharp end), world frame
  tip is "up"      = angle(t, world +z) <= TIP_UP_MAX_DEG

Handover with blunt-only grasps: tool 1 holds the needle at a=A1 (close to the blunt end). Tool 2 can not
take the same spot, so it takes a different spot of the blunt region, a=A2 < A1 (still >= 30 deg);
tool 1 then opens. Nobody ever holds the tip half. Tool 1 first turns the needle upright with its wrist
pitch (the needle is held rigidly, pitch rotates it about the jaw axis), which also puts the tip up.

No goal: the red target ball is not drawn (view subclass) and no waypoint, observation or predicate uses it
(desired_goal is zeros, is_success is the state predicate below).

Success (all must hold for HOLD_STEPS consecutive steps after tool 2 took over):
  1. tool 2 holds the needle (attachment active, both jaws touching) and tool 1 holds nothing (no attachment, no jaw contact)
  2. tool 2's grasp point is on the blunt region (a >= 30 deg) and within GRASP_DIST_MAX of the jaw tip
  3. tip up: angle(t, +z) <= TIP_UP_MAX_DEG
  4. tool 1 released after tool 2 activated (handover event order)
"""
import numpy as np
from scipy.spatial.transform import Rotation
from vantage.tasks.needle_regrasp_oriented import NeedleRegraspOriented, Q_TURN, turn_point, turn_quat, OrientedPsmPair, WORLD_PIVOT_X
from surgical_sim.backends.world_target import WorldTarget
from surgical_sim.backends.bounded_weld import BoundedWeld
from surgical_sim.rendering.main_psm_external import MainNeedleRegraspView
from surgical_sim.rendering.needle_rings import NeedleRingsView

R_NEEDLE = .02          # arc radius, unscaled metres
CENTER_X = .0127        # arc centre in baseLink x
BLUNT_MIN_A = 30.       # blunt-end region: arc parameter a >= 30 deg
A1 = 76.                # tool 1 grasp arc parameter (deg)
A2 = 34.                # tool 2 grasp arc parameter (deg), also in the blunt region
TIP_UP_MAX_DEG = 10.     # needle axis (chord blunt end -> sharp tip) within this angle of world +z at the end
TIP_ABOVE_BLUNT_MIN = .17   # scaled metres: tip at least this far above the blunt end (chord length is .2)
STEADY_MAX = .004       # scaled metres per step: needle centre moves less than this while the end hold is counted
GRASP_DIST_MAX = .03    # scaled metres, jaw tip to needle centreline
HOLD_STEPS = 5
TURN_DEG = 90.          # tool 2 rolls the held needle about the jaw axis (wrist pitch joint) by this much after the handover
LIFT = .08              # scaled metres tool 2 lifts the needle before turning (blunt end clears the table during the swing)
STAGE_Z = 3.76          # scaled metres, world z of the arc centre at the handover
JAW_OFFSET = .0075      # jaw tip link sits this far past the wire along the insertion axis (-x world)


def handover_ok(holds, activated_arm, tool2_jaws, tool1_jaws, arc_a_deg, dist, tip_up_deg, tip_above_blunt, ordered, steady):
    """One step of the NeedleRegraspBluntTipUp predicate (pure). `tool2_jaws` / `tool1_jaws`: per-jaw contact flags of the two tools."""
    ok = (holds and activated_arm == 1 and all(tool2_jaws) and not any(tool1_jaws)
          and arc_a_deg >= BLUNT_MIN_A and dist <= GRASP_DIST_MAX and tip_up_deg <= TIP_UP_MAX_DEG and tip_above_blunt >= TIP_ABOVE_BLUNT_MIN and ordered)
    return bool(ok and steady)


def handover_ordered(grasp_events):
    """Event order of the handover: tool 1 released and tool 2 took the needle (contact_activation or stabilize)."""
    return (any(e['event'] == 'release' and e['arm'] == 0 for e in grasp_events)
            and any(e['event'] in ('contact_activation', 'stabilize') and e['arm'] == 1 for e in grasp_events))


def is_steady(centre, previous, limit=None):
    """The needle centre moved less than `limit` (default STEADY_MAX) since the previous step; False without a previous step."""
    return previous is not None and float(np.linalg.norm(np.asarray(centre) - np.asarray(previous))) < (STEADY_MAX if limit is None else limit)


def arc_local(a_deg, scale=1.):
    a = np.deg2rad(a_deg)
    return np.array([CENTER_X - R_NEEDLE * np.cos(a), R_NEEDLE * np.sin(a), 0.]) * scale


class NeedleRegraspBluntTipUpView(MainNeedleRegraspView):
    """Stock regrasp camera view without the goal marker sphere."""

    def _build(self):
        NeedleRingsView._build(self)
        ground = self.stage.GetPrimAtPath(self.root + '/static')
        if ground:self.camera.register_object(ground, 0)

    def sync(self):
        NeedleRingsView.sync(self)


class NeedleRegraspBluntTipUp(NeedleRegraspOriented):
    max_episode_steps = 140

    def _make_pair(self):
        def turned(box):
            (x0, x1), (y0, y1), z = box[0], box[1], box[2]
            return [[2 * WORLD_PIVOT_X - x1, 2 * WORLD_PIVOT_X - x0], [-y1, -y0], list(z)]
        # Built with the stock (turned) boxes so reset IK is the proven one; the action workspace is then
        # widened with overlapping y ranges so each tool can reach the whole blunt half of a needle centred between them.
        stock = [[[.55, .6], [.01, .08], [.695, .745]], [[.55, .6], [-.08, -.01], [.695, .745]]]
        pair = OrientedPsmPair(scale=self.SCALING, mode='pitch', scene_builder=self._scene,
            workspace_limits=[turned(b) for b in stock], controller_factory=self.controller_factory)
        pair.workspace_stock = pair.workspace.copy()
        wide = [[[.45, .6], [-.03, .08], [.695, .83]], [[.45, .6], [-.08, .03], [.695, .83]]]
        pair.workspace = (np.asarray([turned(b) for b in wide], float) + np.array([0, 0, .0102])[None, :, None]) * self.SCALING
        return pair

    # ---- needle geometry helpers -------------------------------------------------------------
    def needle_pose(self):
        q = self.robot.state.body_q.numpy()[self.needle_bodies['baseLink']]
        return q[:3].astype(float), Rotation.from_quat(q[3:])

    def needle_point(self, a_deg):
        p, R = self.needle_pose()
        return p + R.apply(arc_local(a_deg, self.SCALING))

    def tip_dir(self):
        """Needle axis: unit chord from the blunt end to the sharp tip, world frame."""
        c = self.needle_point(-90.) - self.needle_point(90.)
        return c / np.linalg.norm(c)

    def tangent_dir(self):
        """Outward tangent at the sharp end (local +x), reported alongside the axis."""
        return self.needle_pose()[1].apply([1., 0., 0.])

    def centreline(self, n=181):
        p, R = self.needle_pose()
        a = np.linspace(-90., 90., n)
        loc = np.stack([CENTER_X - R_NEEDLE * np.cos(np.deg2rad(a)), R_NEEDLE * np.sin(np.deg2rad(a)), np.zeros(n)], 1) * self.SCALING
        return a, p + R.apply(loc)

    def grasp_arc(self, arm):
        """(arc parameter a in deg of the centreline point nearest the jaw tip, distance in scaled metres)."""
        tip = self.robot.link_pose(self.pair.prefixes[arm] + '_tool_tip_link')[:3]
        a, pts = self.centreline()
        d = np.linalg.norm(pts - tip, axis=1); i = int(d.argmin())
        return float(a[i]), float(d[i])

    def measure(self):
        """Per-step compliance record for both tools (see module docstring)."""
        from vantage.validation import camera_checks as cc
        t = self.tip_dir(); tip_pt = self.needle_point(-90.); axes = cc.tool_axes(self.robot); rows = []
        ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
        for arm in range(2):
            a, d = self.grasp_arc(arm); tip = self.robot.link_pose(self.pair.prefixes[arm] + '_tool_tip_link')[:3]
            rows.append({'arc_a_deg': a, 'dist': d, 'holds': self._activated == arm and self._contact_constraint is not None,
                         'end': 'blunt' if a >= BLUNT_MIN_A else ('tip' if a <= -BLUNT_MIN_A else 'middle'),
                         'tip_vs_jaw_axis_deg': ang(t, axes[arm]['jaw']),
                         'tip_vs_jaw_to_tip_point_deg': ang(t, tip_pt - tip)})
        z = np.array([0., 0., 1.])
        return {'tip_up_deg': ang(t, z), 'tip_tangent_up_deg': ang(self.tangent_dir(), z),
                'tip_above_blunt': float(tip_pt[2] - self.needle_point(90.)[2]), 'arms': rows}

    # ---- reset: tool 1 holds the needle at the blunt end (a=A1) -------------------------------
    def reset(self, seed=None):
        s = self.SCALING
        if seed is not None:self.rng = np.random.RandomState(seed)
        self.pair = self._make_pair(); self.robot = self.pair.robot
        self.pair.reset_positions(self.pair.workspace_stock.mean(axis=2))
        self.workspace_limits1, self.workspace_limits2 = self.pair.workspace_stock
        model = self.robot.solver.mj_model; mapping = self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._needle_native = int(np.flatnonzero(mapping == self.needle_bodies['baseLink'])[0])
        self._jaws = [[model.body(f'{prefix}_{prefix}_tool_gripper{j}_link').id for j in (1, 2)] for prefix in self.pair.prefixes]
        self._activated = -1; self._contact_constraint = None; self.attachments = []; self.grasp_events = []; self.elapsed_steps = 0
        self.reset_attempts = []; self._hold = 0; self._succeeded_once = False
        w = self.workspace_limits1; span = (w[:, 1] - w[:, 0]) / 3
        for attempt in range(self.max_init_attempts):
            self._release_arm(0)
            self.robot.command({'psm_tool_gripper1_joint': -np.deg2rad(40)})
            self._settle(120)
            pos = self.rng.uniform(w[:, 0] + span, w[:, 1] - span)
            pitch = self.rng.uniform(-105., -75.)
            quat = turn_quat(Rotation.from_euler('xyz', [-90, pitch, 90], degrees=True).as_quat())
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'], pos, quat)
            R = Rotation.from_quat(quat)
            grasp = pos + R.apply(arc_local(A1, s))   # grasp point on the blunt side
            frame = R * Rotation.from_euler('z', -A1, degrees=True)  # frame whose y axis is the wire tangent, like waypoint_5 at 60 deg
            angles = (Q_TURN.inv() * frame).as_euler('xyz', degrees=True)  # source-frame angles
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'], turn_point([0, 0, .01 * s], s), [0, 0, 0, 1])
            tip_quat = turn_quat(Rotation.from_euler('xyz', [90, -90 - angles[1], 90], degrees=True).as_quat())
            target = self.pair.eef_from_tip(grasp + Q_TURN.apply([.0015 * s, 0, 0]), tip_quat)
            measured = self.robot.measured_joints()
            ik = self.pair.kinematics[0].inverse('psm_tool_yaw_link', target, self.pair.active, [measured[n] for n in self.pair.active])
            record = {'attempt': attempt + 1, 'position': pos.tolist(), 'pitch_deg': pitch, 'ik_success': bool(ik['success'])}
            self.reset_attempts.append(record)
            if not ik['success']:continue
            self.robot.command(ik['positions']); self._settle(240)
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'], pos, quat)
            fixed = WorldTarget(self.robot, self.robot.bodies['psm_base_link'], self.needle_bodies['baseLink'], pos)
            fixed.set_target(pos, quat)
            self.robot.command({'psm_tool_gripper1_joint': 0.}); self._settle(120); fixed.release()
            record['jaw_contacts'] = self.jaw_contacts(0)
            if all(record['jaw_contacts']):
                self._activated = 0
                self._contact_constraint = BoundedWeld(self.robot, self.robot.bodies['psm_tool_yaw_link'], self.needle_bodies['baseLink'], max_force=20.)
                self.attachments.append(self._contact_constraint)
            self._settle(240)
            if self._activated >= 0 and not any(self.jaw_contacts(0)):self._release_arm(0)
            record['retained'] = self._activated >= 0
            if record['retained']:break
        else:raise RuntimeError(f'NeedleRegraspBluntTipUp reset failed after {self.max_init_attempts} physical attempts: {self.reset_attempts}')
        self.grasp_events.append({'event': 'reset_grasp', 'arm': 0, 'step': 0})
        self._settle(self.RESET_SETTLE_STEPS)
        self.goal = np.zeros(3)   # no target; kept only because the gym observation dict has the key
        self._plan()
        return self._get_obs()

    # ---- no goal ------------------------------------------------------------------------------
    def _sample_goal(self):return np.zeros(3)
    def _sample_goal_callback(self):pass

    def _get_obs(self):
        obs = super()._get_obs(); obs['desired_goal'] = np.zeros(3); return obs

    def compute_reward(self, achieved, desired, info=None):
        return 0. if getattr(self, '_hold', 0) >= HOLD_STEPS else -1.

    def _is_success(self, achieved, desired):
        m = self.measure(); a2, a1 = m['arms'][1], m['arms'][0]
        ordered = handover_ordered(self.grasp_events)
        c = self.needle_pose()[0]; steady = is_steady(c, getattr(self, '_prev_c', None)); self._prev_c = c
        ok = handover_ok(a2['holds'], self._activated, self.jaw_contacts(1), self.jaw_contacts(0), a2['arc_a_deg'], a2['dist'], m['tip_up_deg'],
                         m['tip_above_blunt'], ordered, steady)
        self._hold = self._hold + 1 if ok else 0
        return bool(self._hold >= HOLD_STEPS)

    # ---- oracle -------------------------------------------------------------------------------
    def _wrist(self, arm, tip_pos, pitch, lock=None):
        lock = self.pair.locked_angles[arm] if lock is None else lock
        rot_yaw = Rotation.from_euler('xyz', [lock[0], pitch, lock[2]])
        tte = self.pair.tip_to_eef[arm]
        tip_rot = rot_yaw * Rotation.from_matrix(tte[:3, :3]).inv()
        return self.pair.eef_from_tip(tip_pos, tip_rot.as_quat(), arm)[:3, 3]

    def _plan(self):
        s = self.SCALING
        p, R = self.needle_pose()
        cx = float(p[0]); zc = STAGE_Z  # staging height of the arc centre (apex .1 above this-.1; clear of the table, wrist inside the clip range)
        centre = np.array([cx, 0., zc])
        # Upright needle (tip along +z, plane = world yz): local x -> +z, local y -> -y, local z -> +x.
        up = Rotation.from_matrix(np.array([[0, 0, 1.], [0, -1., 0], [1., 0, 0]]).T)  # columns = images of local x,y,z
        def grasp(a):
            loc = arc_local(a, s) - np.array([CENTER_X * s, 0, 0])  # relative to the arc centre
            return centre + up.apply(loc) + np.array([-JAW_OFFSET * s, 0, 0])
        p1_pitch = np.deg2rad(A1 - 90.); p2_pitch = np.deg2rad(90. - A2)
        back = np.array([.12, 0, 0])
        g1, g2 = grasp(A1), grasp(A2)
        away = np.array([.12, -.12, .05])
        def wp(t1, j1, pit1, t2, j2, pit2):
            return np.r_[self._wrist(0, t1, pit1), pit1, j1, self._wrist(1, t2, pit2), pit2, j2]
        lift = np.array([0, 0, .0])
        self._waypoints = [
            wp(g1, -.8, p1_pitch, g2 + back + [0, .05, 0], .8, p2_pitch),   # tool 1 carries the needle upright to the staging pose; tool 2 stands off behind
            wp(g1, -.8, p1_pitch, g2 + back, .8, p2_pitch),
            wp(g1, -.8, p1_pitch, g2, .8, p2_pitch),                         # tool 2 inserts, wire between the jaws
            wp(g1, -.8, p1_pitch, g2, -.8, p2_pitch),                        # tool 2 closes
            wp(g1, .8, p1_pitch, g2, -.8, p2_pitch),                         # tool 1 opens: handover
            wp(g1 + away, .8, p1_pitch, g2, -.8, p2_pitch),                  # tool 1 withdraws
            wp(g1 + away, .8, p1_pitch, g2 + [0, 0, LIFT], -.8, p2_pitch),   # tool 2 lifts the needle
        ]
        lock0 = np.array(self.pair.locked_angles[1], float); self._locks = [None] * len(self._waypoints)
        R_hand = Rotation.from_euler('xyz', [lock0[0], p2_pitch, lock0[2]])   # tool 2 wrist orientation at the handover
        self._targets = [None] * len(self._waypoints)
        for k in (1, 2, 3):
            # Turn tool 2's wrist (and so the rigidly held needle) about the world x axis (the jaw axis), the sense that swings the
            # sharp end from sideways to up. The 90 degree turn passes the wrist pitch limit of the single-pitch parametrisation, so each
            # stage is re-expressed as locked roll / yaw plus pitch (the same rotation, euler xyz of Rx(theta) * R_handover).
            R_k = Rotation.from_euler('x', np.deg2rad(TURN_DEG * k / 3)) * R_hand
            e = R_k.as_euler('xyz')
            self._waypoints.append(np.r_[self._wrist(0, g1 + away, p1_pitch), p1_pitch, .8, self._wrist(1, g2 + [0, 0, LIFT], e[1], e), e[1], -.8])
            self._locks.append(e); self._targets.append(R_k)
        self._wp_done = [False] * len(self._waypoints)

    def get_oracle_action(self, obs):
        action = np.array([0., 0., 0., 0., .8, 0., 0., 0., 0., -.8])
        for i, waypoint in enumerate(self._waypoints):
            if self._wp_done[i]:continue
            reached = []
            for arm in range(2):
                a = arm * 5; o = arm * 7
                delta = (waypoint[a:a + 3] - obs['observation'][o:o + 3]) / .01 / self.SCALING
                pitch = np.clip((waypoint[a + 3] - obs['observation'][o + 4]) / np.deg2rad(15), -1, 1)
                if np.abs(delta).max() > 1:delta /= np.abs(delta).max()
                delta *= .5; action[a:a + 5] = np.r_[delta, pitch, waypoint[a + 4]]
                reached.append(np.linalg.norm(delta) * .01 / .5 < 1e-4 and abs(pitch) < .3)
            if self._locks[i] is not None:
                self.pair.locked_angles[1] = np.array([self._locks[i][0], 0., self._locks[i][2]])
                q = self.robot.link_pose('psm2_tool_yaw_link')[3:]
                reached.append(float((Rotation.from_quat(q).inv() * self._targets[i]).magnitude()) < np.deg2rad(4.))
            if i == 3:reached.append(all(self.jaw_contacts(1)))   # tool 1 may open only once both jaws of tool 2 touch the wire
            if all(reached):self._wp_done[i] = True
            break
        return action

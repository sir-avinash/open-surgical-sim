"""Needle-through-rings: seeded task variant, honest passage predicate, closed-loop oracle.

Separate from the source-fidelity port in surgical_sim.tasks.needle_rings (whose
oracle is known to fail and is preserved on purpose). This module reuses the
NeedleRings scene/runtime and adds (a) per-seed needle pose randomisation,
(b) a passage predicate computed from simulator body poses, never from the
demonstration, and (c) a state-machine oracle that reads only the observation.

Geometry (simulator units, SCALING=5):
  needle: open semicircular arc, radius 0.02*2.1, tips at local (0,+-R), apex at
          local (-R,0); frame of link 'waypoint_0' (arc centre) is used.
  ring:   hole axis = local x of baseLink, hole centre at local (0.08406,4.6907,0)*0.03,
          collision hole radius 0.01425 (measured from the convex pieces).
"""
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.needle_rings import NeedleRings

NEEDLE_R = .02 * 2.1
WIRE_R = .0005 * 2.1
RING_CENTER_LOCAL = np.array([.08406, 4.6907, 0.]) * .03
RING_HOLE_R = .01425
GOAL_RING = 8  # source id of the centre blue ring (also the task goal ring)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def needle_arc_points(center, yaw, n=181):
    phi = np.linspace(np.pi / 2, 3 * np.pi / 2, n)
    local = np.c_[NEEDLE_R * np.cos(phi), NEEDLE_R * np.sin(phi), np.zeros(n)]
    return np.asarray(center) + local @ Rotation.from_euler('z', yaw).as_matrix().T


def ring_passage(arc, ring_center, ring_axis, hole_radius=RING_HOLE_R, wire_radius=WIRE_R, min_side=.012):
    """Geometric passage test. Returns (passed, info).

    Passed iff the needle centreline crosses the ring's mid-plane at a point
    inside the opening (clearance for the wire radius) and at least min_side of
    arc length lies on each side of the plane (the body really traverses it).
    """
    arc = np.asarray(arc, float)
    axis = np.asarray(ring_axis, float) / np.linalg.norm(ring_axis)
    rel = arc - np.asarray(ring_center)
    s = rel @ axis
    seg = np.linalg.norm(np.diff(arc, axis=0), axis=1)
    info = {'crossings': [], 'min_side': 0., 'passed': False}
    for i in range(len(s) - 1):
        if s[i] == 0 or s[i] * s[i + 1] < 0:
            t = s[i] / (s[i] - s[i + 1]) if s[i] != s[i + 1] else 0.
            x = rel[i] + t * (rel[i + 1] - rel[i])
            rho = float(np.linalg.norm(x - (x @ axis) * axis))
            side_a = float(seg[:i].sum() + t * seg[i]); side_b = float(seg.sum() - side_a)
            info['crossings'].append({'rho': rho, 'arc_before': side_a, 'arc_after': side_b})
            if rho + wire_radius < hole_radius and min(side_a, side_b) >= min_side:
                info['passed'] = True
                info['min_side'] = max(info['min_side'], min(side_a, side_b))
    return info['passed'], info


class NeedleRingsOracleEnv(NeedleRings):
    """NeedleRings with a seeded needle placement and an honest ring-passage success."""
    HOLD_STEPS = 3
    JITTER_XY = .02
    JITTER_YAW = .5

    def __init__(self, seed=None, *, max_episode_steps=160):
        self._rng_seed = 0 if seed is None else int(seed)
        super().__init__(seed, max_episode_steps=max_episode_steps)

    def reset(self, seed=None):
        if seed is not None:
            self._rng_seed = int(seed)
        self._hold = 0
        self._oracle = NeedleRingsOracle()
        return super().reset(seed)

    def _add(self, b, source_id, path, position, rotation=(0, 0, 0, 1), floating=False, scale=5.):
        if source_id == 13:
            rng = np.random.default_rng(self._rng_seed)
            dx, dy = rng.uniform(-self.JITTER_XY, self.JITTER_XY, 2)
            dyaw = rng.uniform(-self.JITTER_YAW, self.JITTER_YAW)
            position = np.asarray(position, float) + [dx, dy, 0]
            rotation = Rotation.from_euler('z', .15 * np.pi + dyaw).as_quat()
        return super()._add(b, source_id, path, position, rotation, floating, scale)

    # ---- geometry read from simulator state
    def ring_geometry(self, source_id=GOAL_RING):
        pose = self.robot.state.body_q.numpy()[self.source_bodies[source_id]['baseLink']].astype(float)
        rot = Rotation.from_quat(pose[3:]).as_matrix()
        return pose[:3] + rot @ RING_CENTER_LOCAL, rot @ np.array([1., 0., 0.])

    def needle_frame(self):
        pose = self._needle_pose('waypoint_0')
        return pose[:3], Rotation.from_quat(pose[3:]).as_euler('xyz')[2]

    def passage(self):
        center, yaw = self.needle_frame()
        rc, ra = self.ring_geometry()
        return ring_passage(needle_arc_points(center, yaw), rc, ra)

    def _get_obs(self):
        obs = super()._get_obs()
        center, yaw = self.needle_frame()
        rc, ra = self.ring_geometry()
        arm = self.attachment.activated if self.attachment is not None else -1
        obs.update({
            'needle_center': center, 'needle_yaw': float(yaw), 'needle_radius': NEEDLE_R,
            'tool_tip': self.robot.link_pose('psm_tool_tip_link')[:3].astype(float),
            'tool_yaw': float(obs['observation'][5]), 'jaw': float(obs['observation'][6]),
            'ring_center': rc, 'ring_axis': ra, 'ring_hole_radius': RING_HOLE_R,
            'attached': bool(self.attachment is not None and self.attachment.constraint_id is not None and arm == 0),
            'jaws_touching': bool(len(self.object_contacts(0)[0]) and len(self.object_contacts(0)[1]))})
        return obs

    def get_oracle_action(self, obs):
        return self._oracle(obs)

    def step(self, action):
        obs, reward, done, info = super().step(action)
        passed, detail = self.passage()
        self._hold = self._hold + 1 if passed else 0
        info.update({'ring_passed': passed, 'ring_detail': detail,
                     'is_success': float(self._hold >= self.HOLD_STEPS)})
        return obs, reward, done, info


class NeedleRingsOracle:
    """Closed-loop state machine: grasp the needle at its apex, lift, swing it about the
    arc centre so the leading tip enters the ring opening on the arc, and keep going
    until the passage predicate (evaluated by the env) fires."""
    SCALE_POS = .05         # metres of tip motion per unit action (0.01*SCALING)
    SCALE_YAW = np.deg2rad(20.)
    LIFT_CLEAR = .06
    BETA0, BETA1 = np.deg2rad(35.), np.deg2rad(45.)
    BETA_STEP = np.deg2rad(5.)

    def __init__(self):
        self.phase = 'approach'; self.t = 0; self.plan = None; self.grasp = None; self.beta = None; self.retries = 0
        self.log = []

    # ---- planning from observation only
    def _plan(self, obs):
        rc, ra = np.asarray(obs['ring_center']), np.asarray(obs['ring_axis'])
        R = float(obs['needle_radius']); perp = np.array([-ra[1], ra[0], 0.]); perp /= np.linalg.norm(perp)
        best = None
        for side in (1, -1):
            for omega in (1, -1):
                nh = side * perp
                C = rc + R * nh; C[2] = rc[2]
                betas = np.linspace(-self.BETA0, self.BETA1, 25)
                a_p = np.arctan2(-nh[1], -nh[0])
                psi = a_p + omega * betas - omega * np.pi / 2
                tip = C[None, :2] + R * np.c_[np.cos(psi), np.sin(psi)]
                margin = min(tip[:, 1].min() + .01, 2.95 - tip[:, 0].max(), tip[:, 0].min() - 2.52)
                clear = np.linalg.norm(tip - rc[:2], axis=1).min() - .03
                score = min(margin, clear)
                if best is None or score > best[0]:
                    best = (score, side, omega, C, a_p)
        _, side, omega, C, a_p = best
        return {'omega': omega, 'C': C, 'a_p': a_p, 'rc': rc, 'score': best[0]}

    def _pose_at(self, beta):
        p = self.plan; R = self.R
        psi = p['a_p'] + p['omega'] * beta - p['omega'] * np.pi / 2
        yaw = psi - np.pi
        g = self.grasp['g_local']
        c, s = np.cos(yaw), np.sin(yaw)
        xy = p['C'][:2] + np.array([c * g[0] - s * g[1], s * g[0] + c * g[1]])
        return xy, yaw

    def _servo(self, obs, xy, z, yaw, jaw, tol_xy=.003, tol_yaw=np.deg2rad(2)):
        tip = np.asarray(obs['tool_tip'])
        e = np.r_[np.asarray(xy) - tip[:2], z - tip[2]]
        v = e / self.SCALE_POS
        m = np.abs(v).max()
        if m > 1: v = v / m
        ey = wrap(yaw - obs['tool_yaw'])
        a = np.zeros(10)
        a[:3] = v; a[3] = np.clip(ey / self.SCALE_YAW, -1, 1); a[4] = jaw
        a[9] = 1.
        return a, float(np.linalg.norm(e[:2])), float(abs(e[2])), float(abs(ey))

    def __call__(self, obs):
        self.t += 1
        self.R = float(obs['needle_radius'])
        if self.plan is None:
            self.plan = self._plan(obs)
        nc, ny = np.asarray(obs['needle_center']), float(obs['needle_yaw'])
        tip = np.asarray(obs['tool_tip'])
        apex = nc[:2] + self.R * np.array([-np.cos(ny), -np.sin(ny)])
        wire_z = nc[2]
        ring_z = self.plan['rc'][2]
        phase = self.phase
        if phase == 'approach':
            yaw_t = obs['tool_yaw'] + ((ny - obs['tool_yaw'] + np.pi / 2) % np.pi - np.pi / 2)
            a, exy, ez, ey = self._servo(obs, apex, wire_z + .05, yaw_t, 1.)
            if exy < .003 and ey < np.deg2rad(3) and ez < .006: self.phase = 'descend'
        elif phase == 'descend':
            yaw_t = obs['tool_yaw'] + ((ny - obs['tool_yaw'] + np.pi / 2) % np.pi - np.pi / 2)
            a, exy, ez, ey = self._servo(obs, apex, wire_z - .002, yaw_t, 1.)
            if ez < .003 and exy < .004: self.phase = 'close'; self.tc = 0
        elif phase == 'close':
            yaw_t = obs['tool_yaw']
            a, *_ = self._servo(obs, apex, wire_z - .002, yaw_t, -1.)
            a[:3] = 0; self.tc += 1
            if obs['attached']:
                d = tip[:2] - nc[:2]; c, s = np.cos(-ny), np.sin(-ny)
                self.grasp = {'g_local': np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]),
                              'dyaw': wrap(obs['tool_yaw'] - ny), 'dz': nc[2] - tip[2]}
                self.phase = 'lift'
            elif self.tc > 6:  # missed: reopen and retry
                self.retries += 1; self.phase = 'regrasp' if self.retries < 3 else 'fail'
        elif phase == 'regrasp':
            a, exy, ez, ey = self._servo(obs, apex, wire_z + .05, obs['tool_yaw'], 1.)
            if ez < .006: self.phase = 'approach'
        elif phase == 'lift':
            tz = ring_z - self.grasp['dz'] + self.LIFT_CLEAR
            a, exy, ez, ey = self._servo(obs, tip[:2], tz, obs['tool_yaw'], -1.)
            if ez < .006:
                self.phase = 'transport'
        elif phase == 'transport':
            xy, yaw = self._pose_at(-self.BETA0)
            tz = ring_z - self.grasp['dz'] + self.LIFT_CLEAR
            a, exy, ez, ey = self._servo(obs, xy, tz, obs['tool_yaw'] + wrap(yaw - ny), -1.)
            if exy < .004 and ey < np.deg2rad(3): self.phase = 'lower'
        elif phase == 'lower':
            xy, yaw = self._pose_at(-self.BETA0)
            a, exy, ez, ey = self._servo(obs, xy, ring_z - self.grasp['dz'], obs['tool_yaw'] + wrap(yaw - ny), -1.)
            if ez < .003 and exy < .004 and ey < np.deg2rad(3):
                self.phase = 'sweep'; self.beta = -self.BETA0
        elif phase == 'sweep':
            xy, yaw = self._pose_at(self.beta)
            a, exy, ez, ey = self._servo(obs, xy, ring_z - self.grasp['dz'], obs['tool_yaw'] + wrap(yaw - ny), -1.)
            if exy < .004 and ey < np.deg2rad(4):
                self.beta = min(self.beta + self.BETA_STEP, self.BETA1)
        else:
            a = np.zeros(10); a[4] = a[9] = 1.
        self.log.append((self.t, phase))
        return a

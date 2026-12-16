"""Closed-loop gentle oracle for PickAndPlaceRL-v0 (stock oracle left untouched).

Measured failure of the stock oracle: it commands the
jaws closed and, because its grasp waypoint (index 2/7) counts as 'reached' in one step, starts the
lift while the jaws are still closing. On the failing seeds the first (red) object is only nudged
(z rises ~0.02 then drops back), never exceeds the 0.025 lift height the env needs to create its
grasp attachment, and is left on the table. This oracle fixes the sequence:
  APPROACH  hover over the object's waypoint point, jaws open, yaw matched
  DESCEND   to grasp height
  CLOSE     jaws closed, stationary until the measured jaw opening has settled (>= CLOSE_MIN steps)
  LIFT      vertical only, until the object is measurably lifted and the weld exists (object z up)
  TRANSPORT carry above the goal pot, servoing the *object's* xy (not the tool's) onto the goal
  LOWER     descend slowly (jaws closed) to a low drop height above the pot floor
  RELEASE   open jaws with zero motion, wait until open
  RETREAT   rise to clear
Success is never computed here; the env's own is_success is the judge.
Observation layout: eef(3) eulers(3) jaw(1) | objects(6) | obj-eef(6) | waypoint points(6) | angles(6).
"""
import numpy as np

S = 5.
STEP = .01 * S                 # world units per unit action
GRASP_DZ = .0055 * S           # eef height over the object's waypoint point at grasp (source)
HOVER_DZ = .0145 * S
CLEAR_DZ = .10                 # object point height above goal point during transport
TOUCH_H = .004                 # object bottom within this of the plate top counts as contact (0.8 mm SI)
RETREAT_CLEAR = .16            # tool height above plate top at which the retreat is finished
CLOSE_MIN = 3
JAW_TOL = .01


def _wrap(t):
    return (t + np.pi) % (2 * np.pi) - np.pi


class _Geo:
    """Simulator-state measurements (MuJoCo collision geometry), never demonstration data."""
    def __init__(self, env):
        import mujoco
        self.mj = mujoco
        e = getattr(env, 'unwrapped', env)
        self.m = e.robot.solver.mj_model; self.d = e.robot.solver.mj_data
        m = self.m
        nat = e._object_native
        self.obj = [np.flatnonzero((m.geom_bodyid == b) & (m.geom_contype + m.geom_conaffinity > 0)) for b in nat]
        self.verts = {}
        for gs in self.obj:
            for g in gs:
                kk = int(m.geom_dataid[g]); a = int(m.mesh_vertadr[kk]); n = int(m.mesh_vertnum[kk])
                self.verts[int(g)] = m.mesh_vert[a:a + n]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or '' for b in m.geom_bodyid]
        self.plate = [set(g for g in range(m.ngeom) if names[g].startswith(f'pot{i}_')) for i in range(2)]
        self.jaw = set(g for g in range(m.ngeom) if 'tool_gripper' in names[g])
        self.objset = [set(int(g) for g in gs) for gs in self.obj]

    def plate_tops(self, goals):
        m, d = self.m, self.d
        self.mj.mj_forward(m, d)
        tops = []
        for g in goals:
            gid = np.zeros(1, np.int32)
            r = self.mj.mj_ray(m, d, np.array([g[0], g[1], g[2] + 1.]), np.array([0, 0, -1.]), None, 1, -1, gid)
            assert r >= 0 and int(gid[0]) in self.plate[len(tops)], 'plate ray did not hit its plate'
            tops.append(g[2] + 1. - r)
        return tops

    def bottom(self, env, k):
        d = self.d; z = np.inf
        for g in self.obj[k]:
            R = d.geom_xmat[g].reshape(3, 3)
            z = min(z, float((d.geom_xpos[g][2] + self.verts[int(g)] @ R[2]).min()))
        return z

    def _contacts(self, a_set, b_set):
        n = 0
        for c in self.d.contact:
            a, b = int(c.geom[0]), int(c.geom[1])
            if (a in a_set and b in b_set) or (b in a_set and a in b_set):
                n += 1
        return n

    def touching(self, env, k):
        return self._contacts(self.objset[k], self.plate[k]) > 0

    def jaw_touching(self, env, k):
        return self._contacts(self.objset[k], self.jaw) > 0


class GentlePickAndPlaceOracle:
    LIFT_VZ = .6          # vertical command (action units) during the lift phase; default = the validated value

    def __init__(self):
        self.k = 0; self.phase = 'approach'; self.n = 0; self.jaw_hist = []
        self.z0 = None; self.zs = []; self.eef_z0 = None; self.retries = 0
        self.geo = None; self.plate_top = None; self.low_log = []; self.release_trace = []
        self.release_info = {}; self.contact_info = {}; self.rel_log = []

    def _go(self, eef, target, gain=.9, vmax=1., yaw=0.):
        d = (np.asarray(target) - eef) / STEP * gain
        m = np.abs(d).max()
        if m > vmax: d = d / m * vmax
        return d

    def __call__(self, env, obs):
        o = obs['observation']; goal = obs['desired_goal'].reshape(2, 3)
        eef = o[:3]; eef_yaw = o[5]; jaw = o[6]
        if self.geo is None:
            self.geo = _Geo(env); self.plate_top = self.geo.plate_tops(obs['desired_goal'].reshape(2, 3))
        k = self.k
        if k > 1:
            return np.r_[0., 0., 0., 0., .5]
        obj = o[7 + 3 * k:10 + 3 * k]; pt = o[19 + 3 * k:22 + 3 * k]; oyaw = o[27 + 3 * k]
        yaw = oyaw if abs(_wrap(oyaw - eef_yaw)) < abs(_wrap(oyaw + np.pi - eef_yaw)) else _wrap(oyaw + np.pi)
        if self.phase in ('approach', 'descend', 'close'):
            self.yaw_t = yaw if self.phase == 'approach' or not hasattr(self, 'yaw_t') else self.yaw_t
        dyaw = float(np.clip(_wrap(getattr(self, 'yaw_t', yaw) - eef_yaw), -.4, .4))
        self.n += 1
        g = goal[k]
        if self.phase == 'approach':
            tgt = np.r_[pt[:2], pt[2] + HOVER_DZ + .1]
            err = tgt - eef
            if np.abs(err[:2]).max() < .005 and abs(err[2]) < .01 and abs(dyaw) < .03:
                self.phase = 'descend'; self.n = 0
            return np.r_[self._go(eef, tgt, 1., 1.), dyaw, .5]
        if self.phase == 'descend':
            tgt = np.r_[pt[:2], pt[2] + GRASP_DZ]
            err = tgt - eef
            self.zs.append(float(eef[2]))
            # The tool z is clamped by the workspace floor (3.425), which can sit above the grasp
            # target on tilted objects (measured seed 10): accept a stalled descent near the target.
            stalled = len(self.zs) > 4 and max(self.zs[-4:]) - min(self.zs[-4:]) < 5e-4 and abs(err[2]) < .03
            if np.abs(err[:2]).max() < .004 and (abs(err[2]) < .004 or stalled):
                self.zs = []
                self.phase = 'close'; self.n = 0; self.jaw_hist = []; self.z0 = float(pt[2]); self.eef_z0 = None
            return np.r_[self._go(eef, tgt, .8, .6), dyaw, .5]
        if self.phase == 'close':
            self.jaw_hist.append(float(jaw))
            h = self.jaw_hist
            settled = len(h) >= CLOSE_MIN and abs(h[-1] - h[-2]) < JAW_TOL
            if settled:
                self.phase = 'lift'; self.n = 0
            return np.r_[0., 0., 0., 0., -.5]
        if self.phase == 'lift':
            if self.eef_z0 is None: self.eef_z0 = float(eef[2])
            if eef[2] - self.eef_z0 > .06 and pt[2] - self.z0 < .02 and self.retries < 2:
                # Jaws closed on nothing (measured seed 21: jaw opening -> 0, object left on table).
                self.retries += 1; self.phase = 'approach'; self.n = 0; self.eef_z0 = None
                return np.r_[0., 0., .5, 0., .5]
            if pt[2] - self.z0 > .06:
                self.phase = 'transport'; self.n = 0
            return np.r_[0., 0., self.LIFT_VZ, 0., -.5]
        if self.phase == 'transport':
            off = eef - pt                                  # tool-to-object offset (object hangs below tool)
            tgt_pt = np.r_[g[:2], g[2] + CLEAR_DZ]
            tgt = tgt_pt + off
            err = tgt_pt - pt
            if np.abs(err[:2]).max() < .01 and abs(err[2]) < .02:
                self.phase = 'lower'; self.n = 0
            return np.r_[self._go(eef, tgt, 1., .9), 0., -.5]
        if self.phase == 'lower':
            # Lower the object until it is in light contact with the plate: object-bottom height is
            # measured from the simulator's collision geometry, plate-top from a ray cast at start.
            bottom = self.geo.bottom(env, k); h = bottom - self.plate_top[k]
            touching = self.geo.touching(env, k)
            self.low_log.append((float(h), bool(touching)))
            if touching or h < TOUCH_H:
                self.phase = 'settle'; self.n = 0; self.contact_info = {'height_above_plate': float(h), 'touching': bool(touching)}
                return np.r_[0., 0., 0., 0., -.5]
            vz = .6 if h > .06 else (.25 if h > .02 else .1)
            xy = np.clip((g[:2] - pt[:2]) / STEP, -.2, .2)
            return np.r_[xy, -min(vz, max(.05, h / STEP * .5)), 0., -.5]
        if self.phase == 'settle':
            # contact established: stop pushing for one step, then open (release as late as possible)
            self.phase = 'release'; self.n = 0
            self.release_info = {'step_height': float(self.geo.bottom(env, k) - self.plate_top[k]),
                                 'touching': bool(self.geo.touching(env, k))}
            return np.r_[0., 0., 0., 0., -.5]
        if self.phase == 'release':
            # Jaw command is binary in this env (closed / 40 deg); open until the simulator reports
            # zero jaw-object contact, recording the jaw opening at which contact first vanished.
            jaw_touch = self.geo.jaw_touching(env, k)
            self.release_trace.append((float(jaw), bool(jaw_touch)))
            if len(self.release_trace) > 1 and not jaw_touch:
                self.release_info['jaw_opening_at_clear'] = float(jaw)
                self.release_info['steps_to_clear'] = len(self.release_trace) - 1
                self.phase = 'retreat'; self.n = 0
                return np.r_[0., 0., 0., 0., .5]
            return np.r_[0., 0., 0., 0., .5]
        # retreat: straight up, slowly while the jaws are near the object, jaws open
        if self.release_trace or not self.rel_log or self.rel_log[-1]['object'] != k:
            self.rel_log.append({'object': k, **self.contact_info, **self.release_info,
                                 'jaw_trace': list(self.release_trace)}); self.release_trace = []
        if eef[2] > self.plate_top[k] + RETREAT_CLEAR:
            self.k += 1; self.phase = 'approach' if self.k < 2 else 'done'; self.n = 0; self.retries = 0
            return np.r_[0., 0., 0., 0., .5]
        return np.r_[0., 0., .25 if eef[2] < self.plate_top[k] + .08 else .8, 0., .5]

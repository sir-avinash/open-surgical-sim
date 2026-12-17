"""Closed-loop oracle for NeedlePickCentre (privileged: reads the needle frame from the simulator).

Phases: orient (arched only: turn the jaws horizontal at a safe height) -> above -> descend -> close ->
lift (straight up until the bounded weld is established and the grasp point is well clear of the mat) ->
carry (rotate the wrist so the needle's tip direction points up and its plane faces the camera, while
moving the needle COM to the camera-axis goal point). Grasp is always at the BLUNT end.
Jaw frame (tool_yaw_link): column 0 = jaw opening, column 1 = jaw (tip) axis t, column 2 = hinge.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from vantage.tasks.needle_pick_contact import JAW_LEN
from vantage.tasks import needle_pick_centre as T

INS = .0023            # jaw tip passes the wire centre-line by this much (sim)
TIP_CLEARANCE = .0008
STANDOFF_FLAT, STANDOFF_ARCH = .025, .04
LIFT_G = .23           # grasp point height above the pad before the wrist turns
HOVER = .19            # eef height above the pad while orienting (arched)
GAIN = .6


def _cols(*c):return np.stack(c, 1)


class CentreOracle:
    LIFT_CMD = None        # None = validated behaviour (full-speed lift). A number in (0,1] limits the vertical command of FLAT-needle lifts until the bounded weld exists (toy-dataset fix round; arched needles keep the validated lift: slowing them raised 'no feasible carry plan' on seed 1000)
    def __init__(self, env):
        self.env = env; self.phase = 'orient'; self.steps = 0; self.flavor = None; self.rel = None
        n = env.needle_state()
        self.kind = 'flat' if abs(n.Rn.apply([0, 0, 1.])[2]) > .9 else 'arched'
        self.phase = 'orient' if self.kind == 'arched' else 'above'
        self.log = []

    # ---- frames ----
    def _grasp(self, n):
        Gn = T.arc_point(T.BLUNT_DEG + T.GRASP_DEG)
        er = -Gn / np.linalg.norm(Gn)
        return n.C + n.Rn.apply(Gn), Gn, er

    def _target_Rnf(self, s, psi=None, tilt=0., tilt_az=0.):
        """Needle orientation to reach: x_N (tip direction) = up, tilted by `tilt` toward azimuth `tilt_az`; z_N (plane normal) as
        close as possible to s * (camera bearing turned by psi) while orthogonal to x_N."""
        psi = self.flavor['psi'] if psi is None else psi
        b = Rotation.from_euler('z', psi).apply(self.env.bearing)
        x = np.array([np.sin(tilt) * np.cos(tilt_az), np.sin(tilt) * np.sin(tilt_az), np.cos(tilt)])
        z = s * b; z = z - (z @ x) * x; z /= np.linalg.norm(z); y = np.cross(z, x)
        return _cols(x, y, z)

    def _poses_for(self, n, s1, s2, psi, dirn):
        """Nominal pose chain (orient/pre/grasp/lift/carry) for one candidate flavor; returns list of (pos, R)."""
        env = self.env
        G, Gn, er = self._grasp(n); Rn = n.Rn.as_matrix()
        rel = _cols(s1 * er, s2 * np.array([0, 0, 1.]), np.cross(s1 * er, s2 * np.array([0, 0, 1.])))
        R0 = Rn @ rel; Rf = self._target_Rnf(s2, psi) @ rel
        rv = (Rotation.from_matrix(Rf) * Rotation.from_matrix(R0).inv()).as_rotvec(); th = np.linalg.norm(rv)
        if dirn < 0 and th > 1e-6: rv = -rv / th * (2 * np.pi - th)
        geff = self._eef_for(G, R0)
        if self.kind == 'flat':
            geff = geff.copy(); geff[2] = env.pad_top + TIP_CLEARANCE + JAW_LEN; pre = geff + [0, 0, STANDOFF_FLAT]
        else: pre = geff - STANDOFF_ARCH * R0[:, 1]
        com_n = n.Rn.inv().apply(n.com - n.C)
        Gf = env.goal - self._target_Rnf(s2, psi) @ (com_n - Gn)
        eef_f = self._eef_for(Gf, Rf)
        lift = np.r_[geff[:2], geff[2] + (LIFT_G - (G[2] - env.pad_top)) + .01]
        chain = []
        if self.kind == 'arched': chain.append((np.r_[pre[:2], env.pad_top + HOVER], R0))
        chain += [(pre, R0), (geff, R0), (lift, R0)]
        for p in np.linspace(0, 1, 21)[1:]:
            chain.append(((1 - p) * lift + p * eef_f, (Rotation.from_rotvec(p * rv) * Rotation.from_matrix(R0)).as_matrix()))
        return chain, rel, th, rv

    def _feasible(self, chain):
        env = self.env
        meas = env.robot.measured_joints()
        q = [meas[n] for n in env.active]
        cur_p = env.robot.link_pose('psm_tool_yaw_link')[:3]; cur_R = Rotation.from_quat(env.robot.link_pose('psm_tool_yaw_link')[3:])
        worst = 0.
        fwd = env.camera()['forward']; vlim = np.cos(np.deg2rad(85.))     # jaw and shaft must stay <= 85 deg from the camera forward
        for pos, R in chain:
            tgt = Rotation.from_matrix(R)
            nsteps = max(1, int(np.ceil(max(np.linalg.norm(pos - cur_p) / .05, (tgt * cur_R.inv()).magnitude() / np.deg2rad(10)))))
            sl = Slerp([0, 1], Rotation.concatenate([cur_R, tgt]))
            for k in range(1, nsteps + 1):
                f = k / nsteps
                T4 = np.eye(4); T4[:3, 3] = cur_p + f * (pos - cur_p); T4[:3, :3] = sl([f]).as_matrix()[0]
                res = env.kinematics.inverse('psm_tool_yaw_link', T4, env.active, q)
                if not res['success']: return False, 9.
                q = [res['positions'][n] for n in env.active]
                if T4[:3, :3][:, 1] @ fwd < vlim: return False, 9.
                worst = max(worst, abs(q[4]) / 1.3963, abs(q[5]) / 1.3963, abs(q[3]) / 4.5379)
            cur_p, cur_R = pos, tgt
        return worst < .985, worst

    def _replan_carry(self, n, Gn, Rc, eef):
        """Choose the final needle orientation, rotation direction and plane heading from the ACTUAL jaw-needle pose at carry
        entry (the needle pivots in the jaws before the weld forms, so the nominal pose is not kept). Tip direction is up within
        12 deg (success needs <= 15 deg); preference by cost |psi|/30 deg + tilt/12 deg; final pose IK first, then the chain."""
        env = self.env; s2 = self.flavor['s2']; com_n = n.Rn.inv().apply(n.com - n.C)
        best = None; tried = []
        cands = []
        for tilt in (0, 6, 12):
            for az in ((0,) if tilt == 0 else (0, 90, 180, 270)):
                for psi in (0, -20, 20, -40, 40, -60, 60, -80, 80):
                    for sg in (s2, -s2):
                        cands.append((tilt, az, psi, sg))
        cands.sort(key=lambda c: abs(c[2]) / 30. + c[0] / 12.)   # prefer a face-on plane (small |psi|) and a tip exactly up (small tilt)
        meas = env.robot.measured_joints(); q0 = [meas[k] for k in env.active]
        for tilt, az, psi, sg in cands:
            Rnf = self._target_Rnf(sg, np.deg2rad(psi), np.deg2rad(tilt), np.deg2rad(az)); Rf = Rnf @ self.rel
            eef_f = self._eef_for(env.goal - Rnf @ (com_n - Gn), Rf)
            T4 = np.eye(4); T4[:3, :3] = Rf; T4[:3, 3] = eef_f
            if not env.kinematics.inverse('psm_tool_yaw_link', T4, env.active, q0)['success'] and not env.kinematics.inverse('psm_tool_yaw_link', T4, env.active, [0, 0, .5, 0, 0, 0])['success']:
                continue
            rv0 = (Rotation.from_matrix(Rf) * Rotation.from_matrix(Rc).inv()).as_rotvec(); th = np.linalg.norm(rv0)
            for dirn in (1, -1):
                rv = rv0 if dirn > 0 else (-rv0 / th * (2 * np.pi - th) if th > 1e-6 else rv0)
                chain = [((1 - p) * eef + p * eef_f, (Rotation.from_rotvec(p * rv) * Rotation.from_matrix(Rc)).as_matrix())
                         for p in np.linspace(0, 1, 21)[1:]]
                ok, worst = self._feasible(chain); tried.append((tilt, az, psi, int(sg), dirn, bool(ok), round(float(worst), 3)))
                if ok and worst < .97: best = (worst, dirn, np.deg2rad(psi), sg, np.deg2rad(tilt), np.deg2rad(az)); break
            if best is not None: break
        self.carry_tried = tried
        if best is None: raise RuntimeError(f'no feasible carry plan: {tried[-6:]}')
        self.carry = dict(dirn=best[1], psi=best[2], sign=best[3], tilt=best[4], tilt_az=best[5], worst_limit_frac=float(best[0]))

    def _choose(self, n):
        nw = n.Rn.apply([0, 0, 1.])
        s2 = -np.sign(nw[2]) if self.kind == 'flat' else np.sign(nw @ self.env.bearing)
        best = None; tried = []
        for psi in np.deg2rad([0., -20., -35., -50.]):
            for s1 in (1., -1.):
                for dirn in (1, -1):
                    chain, rel, th, rv = self._poses_for(n, s1, s2, psi, dirn)
                    ok, worst = self._feasible(chain)
                    tried.append((float(np.degrees(psi)), s1, dirn, ok, round(float(worst), 3)))
                    if ok and (best is None or worst < best[0]):best = (worst, s1, dirn, psi, rel, th, rv)
            if best is not None and best[0] < .95: break
        self.plan_tried = tried
        if best is None: raise RuntimeError(f'no feasible wrist plan: {tried}')
        self.flavor = dict(s1=best[1], s2=s2, dirn=best[2], psi=best[3], rel=best[4], turn_deg=float(np.degrees(best[5])),
                           worst_limit_frac=float(best[0]))

    def _eef_for(self, G, R):return G - (JAW_LEN - INS) * R[:, 1]

    def act(self, obs):
        env = self.env; s = env.SCALING
        eef_pose = env.robot.link_pose('psm_tool_yaw_link'); eef = eef_pose[:3]
        Rcur = Rotation.from_quat(eef_pose[3:]); Rc = Rcur.as_matrix()
        n = env.needle_state()
        if self.flavor is None:self._choose(n)
        G, Gn, er = self._grasp(n)
        R0 = n.Rn.as_matrix() @ self.flavor['rel']
        t0 = R0[:, 1]
        grasp_eef = self._eef_for(G, R0)
        if self.kind == 'flat':
            grasp_eef = grasp_eef.copy(); grasp_eef[2] = env.pad_top + TIP_CLEARANCE + JAW_LEN
            pre = grasp_eef + [0, 0, STANDOFF_FLAT]
        else:
            pre = grasp_eef - STANDOFF_ARCH * t0
        rot = Rotation.from_matrix(R0); g = .5
        ph = self.phase
        tip_ctr = eef + JAW_LEN * Rc[:, 1]
        rot_err = (rot * Rcur.inv()).magnitude()
        near = lambda t, tol: np.linalg.norm(eef - t) < tol
        if ph == 'orient':
            tgt = np.r_[pre[:2], env.pad_top + HOVER]
            if near(tgt, .01) and rot_err < np.deg2rad(4): ph = 'above'
        if ph == 'above':
            tgt = pre
            if near(tgt, .004) and rot_err < np.deg2rad(3): ph = 'descend'
        if ph == 'descend':
            tgt = grasp_eef
            axis = (grasp_eef - pre) / np.linalg.norm(grasp_eef - pre)
            lat = np.linalg.norm((eef - grasp_eef) - ((eef - grasp_eef) @ axis) * axis)
            if near(tgt, .003): ph = 'close'; self.steps = 0
            elif lat > .012: ph = 'above'
        if ph == 'close':
            tgt, g = grasp_eef, -.5
            self.steps += 1
            if env._activated >= 0 and self.steps >= 2: ph = 'lift'; self.rel = n.Rn.inv().as_matrix() @ Rc; self.lift_R = Rc.copy(); self.prog = 0.; self.prog_rot = Rcur; self.lift_pos = eef.copy()
            elif self.steps > 6: ph = 'above'
        if ph == 'lift':
            g = -.5
            # lost: the jaws no longer hold the needle. Before the weld exists `_activated` stays set after the needle slips out (only a release clears it), so the missing weld counts as well; the
            # jaw-opening command of 'above' then releases the stale activation and the grasp is retried.
            lost = (env._activated < 0 or env._contact_constraint is None) and np.linalg.norm(tip_ctr - G) > .03
            if lost: ph = 'above'; self.rel = None
            else:
                tgt = np.r_[eef[:2], eef[2] + (.1 if (self.LIFT_CMD is None or self.kind != 'flat' or env._contact_constraint is not None) else self.LIFT_CMD * .05 / GAIN)]
                if env._contact_constraint is not None and G[2] - env.pad_top >= LIFT_G:
                    ph = 'carry'; self.lift_pos = eef.copy(); self.prog = 0.; self.prog_rot = Rcur; self.lift_R = Rc.copy()
                    self.rel = n.Rn.inv().as_matrix() @ Rc      # actual jaw-needle pose after the weld (the needle may have swung)
                    self._replan_carry(n, Gn, Rc, eef)
        if ph == 'carry':
            g = -.5
            if env._activated < 0 and np.linalg.norm(tip_ctr - G) > .03: ph = 'above'; self.rel = None
            else:
                Rnf = self._target_Rnf(self.carry['sign'], self.carry['psi'], self.carry['tilt'], self.carry['tilt_az'])
                Rf = Rnf @ self.rel
                Rl = Rotation.from_matrix(self.lift_R)
                rv = (Rotation.from_matrix(Rf) * Rl.inv()).as_rotvec(); th = np.linalg.norm(rv)
                if self.carry['dirn'] < 0 and th > 1e-6: rv = -rv / th * (2 * np.pi - th); th = 2 * np.pi - th
                if (self.prog_rot * Rcur.inv()).magnitude() < np.deg2rad(12): self.prog = min(1., self.prog + .8 * T.ROT_RATE / max(th, .2))
                self.prog_rot = Rotation.from_rotvec(self.prog * rv) * Rl
                rot = self.prog_rot
                com_n = n.Rn.inv().apply(n.com - n.C)
                Gf = env.goal - Rnf @ (com_n - Gn)
                tgt = (1 - self.prog) * self.lift_pos + self.prog * self._eef_for(Gf, Rf)
                if self.prog >= .999: tgt = eef + (env.goal - n.com)    # closed loop on the needle COM at the end
        # re-assign per-phase targets after transitions (a transition to an earlier phase)
        if ph == 'above': tgt, g, rot = pre, .5, Rotation.from_matrix(R0)
        elif ph == 'orient': tgt, g = np.r_[pre[:2], env.pad_top + HOVER], .5
        elif ph == 'descend': tgt, g = grasp_eef, .5
        elif ph == 'close': tgt, g = grasp_eef, -.5
        if ph == 'lift': rot = Rotation.from_matrix(self.lift_R)
        self.phase = ph
        env.rot_goal = rot
        delta = (np.asarray(tgt) - eef) / .05 * GAIN
        if np.abs(delta).max() > 1:delta /= np.abs(delta).max()
        return np.r_[delta, 0., g]

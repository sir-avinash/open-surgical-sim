"""NeedleRings v2: one simulated round of suturing, ending with the needle held vertical, sharp end up.

Right tool = psm (base y>0, image right), left tool = psm2. Red ball / target ring as in needle_rings_regrasp.py.
  1. right tool passes the needle through the target ring (sharp end leading), as in v1;
  2. handover to the left tool beyond the ring (right opens only after both left jaws touch the wire), right withdraws;
  3. handover back: right tool re-grasps the BLUNT-END region lengthwise (jaw axis horizontal, along the wire tangent at the
     blunt end, i.e. perpendicular to the blunt->sharp chord), left opens only after both right jaws touch, left withdraws;
     the right tool then rolls about its jaw axis by 90 deg, pivoting at the wire's crossing point in the ring opening, which turns
     the needle plane upright and the chord to vertical with the sharp end up.
Only the right tool changes its orientation (IK checked offline: the left tool cannot reach the horizontal jaw pose, its tool-yaw
joint would need -2.1 rad against a 1.396 limit; the right tool needs -1.17 rad).
"""
import numpy as np
from scipy.spatial.transform import Rotation
from vantage.tasks import needle_rings_regrasp as v1
from vantage.tasks.needle_rings_regrasp import (NeedleRingsRegrasp, NeedleRingsRegraspOracle, BLUNT_MIN_A, GRASP_DIST_MAX,
                                                             STEADY_MAX, HOLD_STEPS, TIP_UP_MAX_DEG, NEEDLE_R, wrap)

A_R = 84.            # right tool's second grasp (arc parameter, deg), blunt end region
ROLL_STEP = np.deg2rad(5.)
GRIP_ADVANCE = .010
EEF_OFFSET = .051    # jaw tip is this far from the tool_yaw_link origin along the jaw axis


from surgical_sim.envs.needle_rings import NeedleRingsAttachment


class NeedleRingsRegraspV2(NeedleRingsRegrasp):
    ATTACHMENT_CLASS = NeedleRingsAttachment   # stock weld cap (20)
    require_tip_up = False
    upright_turn = False

    def __init__(self, seed=None, *, max_episode_steps=320):
        self._prev_c2 = None
        super().__init__(seed, max_episode_steps=max_episode_steps)

    def reset(self, seed=None):
        self.handovers = []; self._rel = None; self._prev_h2 = -1; self._hold2 = 0; self._prev_jt = [False, False]; self.segments = []; self._seg = None
        obs = super().reset(seed)
        self._oracle = NeedleRingsRegraspV2Oracle()
        return obs

    def episode_report(self):
        out = super().episode_report()
        out['handovers'] = self.handovers
        out['segments'] = [{'arm': a, 'tool': ('right', 'left')[a], 'steps': [r[0] for r in rows][:1] + [rows[-1][0]], 'n': len(rows),
                            'arc_a_deg_range': [min(r[1] for r in rows), max(r[1] for r in rows)],
                            'sharp_vs_jaw_to_sharp_deg_range': [min(r[2] for r in rows), max(r[2] for r in rows)],
                            'chord_vs_jaw_axis_deg_range': [min(r[3] for r in rows), max(r[3] for r in rows)],
                            'grasp_dist_max': max(r[4] for r in rows)} for a, rows in self.segments]
        out['end_pose'] = {'tip_up_deg': self._m['tip_up_deg'], 'blunt_side': self._m['blunt_side'], 'sharp_side': self._m['sharp_side']}
        out['weld_cap'] = self.attachment.MAX_FORCE
        out['jaw_axis_roll_info'] = getattr(self._oracle, 'roll_info', None)
        return out

    def step(self, action):
        obs, reward, done, info = super().step(action)
        m = self._m; h = obs['holder']; step = self.elapsed_steps
        if h != self._prev_h2:
            if h < 0 and self._prev_h2 >= 0:      # the holder let go: remember who, when, and whether the other tool's jaws touched
                self._rel = {'arm': self._prev_h2, 'step': step, 'jt_before': [bool(x) for x in self._prev_jt]}
            if h >= 0 and self._rel is not None and self._rel['arm'] != h and step - self._rel['step'] <= 3:
                self.handovers.append({'step': step, 'release_step': self._rel['step'], 'from': ('right', 'left')[self._rel['arm']], 'to': ('right', 'left')[h],
                                       'receiver_both_jaws_touching_before_release_step': self._rel['jt_before'][h],
                                       'receiver_grasp_arc_a_deg': m['arms'][h]['arc_a_deg'], 'receiver_grasp_dist': m['arms'][h]['dist']})
                self._rel = None
            elif h >= 0 and self._prev_h2 >= 0 and self._prev_h2 != h:   # direct transfer within one step
                self.handovers.append({'step': step, 'release_step': step, 'from': ('right', 'left')[self._prev_h2], 'to': ('right', 'left')[h],
                                       'receiver_both_jaws_touching_before_release_step': bool(self._prev_jt[h]),
                                       'receiver_grasp_arc_a_deg': m['arms'][h]['arc_a_deg'], 'receiver_grasp_dist': m['arms'][h]['dist']})
            self._seg = None
        if h >= 0:
            if self._seg is None: self._seg = (h, []); self.segments.append(self._seg)
            a = m['arms'][h]; self._seg[1].append((step, a['arc_a_deg'], a['sharp_vs_jaw_to_sharp_deg'], a['chord_vs_jaw_axis_deg'], a['dist']))
        self._prev_h2 = h; self._prev_jt = list(obs['jaw_touch'])
        hv = self.handovers
        ordered = (len(hv) >= 2 and hv[0]['from'] == 'right' and hv[0]['to'] == 'left' and hv[0]['receiver_both_jaws_touching_before_release_step']
                   and hv[1]['from'] == 'left' and hv[1]['to'] == 'right' and hv[1]['receiver_both_jaws_touching_before_release_step'])
        a0 = m['arms'][0]
        c = self.needle_frame()[0]; steady = self._prev_c2 is not None and float(np.linalg.norm(c - self._prev_c2)) < STEADY_MAX; self._prev_c2 = c
        ok = (h == 0 and obs['jaw_touch'][0] and not obs['jaw_touch'][1] and info['ring_passed'] and a0['arc_a_deg'] >= BLUNT_MIN_A and a0['dist'] <= GRASP_DIST_MAX
              and m['tip_up_deg'] <= TIP_UP_MAX_DEG and ordered and steady)
        self._hold2 = self._hold2 + 1 if ok else 0
        info.update({'v2_predicate_now': bool(ok), 'v2_parts': {'right_holds': h == 0, 'right_jaws': bool(obs['jaw_touch'][0]), 'left_clear': not obs['jaw_touch'][1],
                     'threaded': bool(info['ring_passed']), 'blunt': a0['arc_a_deg'] >= BLUNT_MIN_A, 'near': a0['dist'] <= GRASP_DIST_MAX,
                     'tip_up': m['tip_up_deg'] <= TIP_UP_MAX_DEG, 'ordered': bool(ordered), 'steady': bool(steady)}, 'is_success': float(self._hold2 >= HOLD_STEPS)})
        return obs, reward, done, info

    def _finish_step(self, grips):
        """As NeedleRings._finish_step, but the arm that opens is processed before the arm that closes, so a handover in either
        direction (right->left or left->right) transfers the weld within one step; the stock order only supports arm 0 -> arm 1."""
        for arm in sorted((0, 1), key=lambda a: grips[a] < 0):
            self.attachment.command(arm, grips[arm], self.object_contacts(arm))
        for _ in range(48): self.robot.step()
        arm = self.attachment.activated
        contacts = self.object_contacts(arm) if arm >= 0 else [[], []]
        self.attachment.update(0., 0., contacts)
        from surgical_sim.tasks.contracts import success
        self.elapsed_steps += 1; obs = self._get_obs(); done = self.elapsed_steps >= self.max_episode_steps
        return obs, self.compute_reward(obs['achieved_goal'], self.goal), done, {
            'is_success': success(obs['achieved_goal'], self.goal), 'TimeLimit.truncated': done, 'backend': 'newton', 'horizon_source': 'port rollout budget'}


# _prev_c2 must exist before the first step
_orig_reset = NeedleRingsRegraspV2.reset
def _reset(self, seed=None):
    self._prev_c2 = None
    return _orig_reset(self, seed)
NeedleRingsRegraspV2.reset = _reset


class NeedleRingsRegraspV2Oracle(NeedleRingsRegraspOracle):
    V2 = ('r2_pre', 'r2_lower', 'r2_advance', 'r2_close', 'l_open', 'l_up', 'l_away', 'r3_roll', 'vhold', 'v2fail')

    def _geom(self, obs):
        R = float(obs['needle_radius']); nr = Rotation.from_quat(obs['needle_quat']); nc = np.asarray(obs['needle_center'])
        loc = lambda a: R * np.array([np.cos(np.deg2rad(180 - a)), np.sin(np.deg2rad(180 - a)), 0.])
        grasp = nc + nr.apply(loc(A_R)); blunt = nc + nr.apply(loc(90.)); sharp = nc + nr.apply(loc(-90.))
        xloc = nr.apply([1., 0., 0.]); d = -np.array([xloc[0], xloc[1], 0.]); d /= np.linalg.norm(d)   # from the blunt end into the wire body
        g = np.array([0., 0., -1.]); Re = Rotation.from_matrix(np.stack([g, d, np.cross(g, d)], axis=1))
        chord = (sharp - blunt) / np.linalg.norm(sharp - blunt)
        return grasp, d, Re, chord

    def _goto(self, obs, arm, eef, rot, pos_step=.02, rot_step=np.deg2rad(6.)):
        """Move one arm's yaw-link pose toward (eef, rot) by a bounded step; return (pos error, rot error) to the final target."""
        cur = obs['eef_poses'][arm]; cp, cr = cur[:3], Rotation.from_quat(cur[3:])
        dp = np.asarray(eef) - cp; n = np.linalg.norm(dp)
        newp = cp + dp * min(1., pos_step / n) if n > 1e-9 else cp
        rv = (rot * cr.inv()).as_rotvec(); an = np.linalg.norm(rv)
        newr = Rotation.from_rotvec(rv * min(1., rot_step / an)) * cr if an > 1e-9 else cr
        self.pose_target = {arm: (newp, newr)}
        return float(n), float(an)

    def __call__(self, obs):
        if self.phase not in self.V2:
            a = super().__call__(obs)
            if self.phase == 'hold': self._set('r2_pre')
            return a
        self.t += 1; self.ph_t += 1; ph = self.phase
        t1, t2 = obs['tool_tips']; grasp, d, Re, chord = self._geom(obs); wz = float(obs['needle_center'][2])
        a1 = np.zeros(5); a1[4] = 1.; a2 = np.zeros(5); a2[4] = -1.      # left keeps holding by default
        def hold_left(): 
            x, *_ = self._servo(obs, 1, t2[:2], t2[2], yaw=obs['tool_yaws'][1], jaw=-1.); x[:4] = 0; return x
        if ph in ('r2_pre', 'r2_lower', 'r2_advance', 'r2_close'):
            a2 = hold_left()
            if ph == 'r2_pre': tip = grasp - d * .05 + np.array([0, 0, .05])
            elif ph == 'r2_lower': tip = grasp - d * .05
            else: tip = grasp + d * GRIP_ADVANCE   # jaws slide over the wire: ~7 mm of wire from the blunt end lies between the jaw faces
            pe, re_ = self._goto(obs, 0, tip - EEF_OFFSET * d, Re)
            a1[4] = 1. if ph != 'r2_close' else -1.
            if ph == 'r2_pre' and pe < .004 and re_ < np.deg2rad(4.): self._set('r2_lower')
            elif ph == 'r2_lower' and pe < .004 and re_ < np.deg2rad(4.): self._set('r2_advance')
            elif ph == 'r2_advance' and pe < .003: self._set('r2_close')
            elif ph == 'r2_close':
                if obs['jaw_touch'][0] and self.ph_t >= 6: self._set('l_open')
                elif self.ph_t > 10: self._set('v2fail')
        elif ph == 'l_open':
            a1[4] = -1.; a2 = np.zeros(5); a2[4] = 1.          # left opens only now: both right jaws touch the wire
            if obs['holder'] == 0 and not obs['jaw_touch'][1]: self._set('l_up')
            elif self.ph_t > 10: self._set('v2fail')
        elif ph in ('l_up', 'l_away'):
            a1[4] = -1.
            rcz = self.plan['rc'][2]
            if ph == 'l_up':
                a2, exy, ez, ey = self._servo(obs, 1, t2[:2], rcz - self.dz1 + self.CLEAR + .03, yaw=obs['tool_yaws'][1], jaw=1.)
                if ez < .008: self._set('l_away')
            else:
                v = t2[:2] - self.plan['rc'][:2]; away = t2[:2] + v / max(np.linalg.norm(v), 1e-6) * .06
                a2, exy, ez, ey = self._servo(obs, 1, away, rcz - self.dz1 + self.CLEAR + .03, yaw=obs['tool_yaws'][1], jaw=1.)
                if exy < .01 or self.ph_t > 6:
                    self._set('r3_roll'); self._roll_init(obs, d, chord)
        elif ph == 'r3_roll':
            a1[4] = -1.; a2 = np.zeros(5); a2[4] = 1.
            e = obs['eef_poses'][0]; tp, tr = self.pose_target[0]
            perr = float(np.linalg.norm(e[:3] - tp)); rerr = float((Rotation.from_quat(e[3:]).inv() * tr).magnitude())
            lag = self._grasp_dist_arm(obs, 0) - self.d0
            if (perr < .004 and rerr < np.deg2rad(4.) and lag < .004) or self.ph_t > 600:
                if self.k_roll >= self.n_roll: self._set('vhold')
                else: self.k_roll += 1; self._roll_target()
        else:   # vhold / v2fail
            a1[4] = -1. if ph == 'vhold' else 1.; a2 = np.zeros(5); a2[4] = 1.
        self.log.append((self.t, ph))
        return np.r_[a1, a2]

    def _grasp_dist_arm(self, obs, arm):
        R = float(obs['needle_radius']); nr = Rotation.from_quat(obs['needle_quat'])
        phi = np.deg2rad(np.linspace(90., 270., 361)); loc = R * np.c_[np.cos(phi), np.sin(phi), np.zeros(len(phi))]
        pts = np.asarray(obs['needle_center']) + nr.apply(loc)
        return float(np.linalg.norm(pts - obs['tool_tips'][arm], axis=1).min())

    def _roll_init(self, obs, d, chord):
        R = float(obs['needle_radius']); nr = Rotation.from_quat(obs['needle_quat']); rc, ra = np.asarray(obs['ring_center']), np.asarray(obs['ring_axis'])
        phi = np.deg2rad(np.linspace(90., 270., 361)); loc = R * np.c_[np.cos(phi), np.sin(phi), np.zeros(len(phi))]
        pts = np.asarray(obs['needle_center']) + nr.apply(loc); sd = (pts - rc) @ ra
        c = [(np.linalg.norm(pts[i] - rc), pts[i] + sd[i] / (sd[i] - sd[i + 1]) * (pts[i + 1] - pts[i])) for i in range(len(sd) - 1) if sd[i] * sd[i + 1] < 0]
        self.pivot = min(c, key=lambda x: x[0])[1]
        z = np.array([0., 0., 1.])
        # roll about the jaw axis d by the angle that brings the (measured) blunt->sharp chord closest to +z
        u = z - (z @ d) * d; u /= np.linalg.norm(u); w = np.cross(d, u)
        self.roll_theta = float(np.arctan2(-(chord @ w), chord @ u))
        self.roll_sign = 1
        self.roll_axis = d; self.e0 = obs['eef_poses'][0].copy(); self.tip0 = np.asarray(obs['tool_tips'][0]).copy()
        self.n_roll = max(1, int(np.ceil(abs(np.degrees(self.roll_theta)) / np.degrees(ROLL_STEP)))); self.k_roll = 0; self.d0 = self._grasp_dist_arm(obs, 0)
        self.roll_info = {'pivot': self.pivot.tolist(), 'jaw_axis': d.tolist(), 'roll_theta_deg': float(np.degrees(self.roll_theta)), 'chord_before': chord.tolist()}
        self.pose_target = {0: (self.e0[:3].copy(), Rotation.from_quat(self.e0[3:]))}

    def _roll_target(self):
        q = Rotation.from_rotvec(self.roll_axis * self.roll_theta * self.k_roll / self.n_roll)
        tip = self.pivot + q.apply(self.tip0 - self.pivot)
        eef = tip - EEF_OFFSET * self.roll_axis
        self.pose_target = {0: (eef, q * Rotation.from_quat(self.e0[3:]))}

"""Bimanual gentle oracle for BiPegTransfer (variant `BiPegTransferFar`; the stock oracle and env are untouched).

Roles. First arm = psm2 (action[5:10]) gives the block. Second arm = psm (action[0:5]) receives it and places it on the
target peg, the peg farthest from the first arm (outside the first arm's action workspace; see bipeg_transfer_far).

Phases (success is never computed here; the env's `is_success` is the judge):
  source     stock waypoints 0..4: first arm approaches, grasps, lifts and presents the block at the transfer point;
             second arm waits above it with jaws open.
  h_descend  second arm descends beside the presented lobe.
  h_close    second arm closes on the block; first arm keeps holding.
  h_confirm  GATE: second arm's two jaws both touch the block, its jaw joint is steady and held open by the lobe
             (not shut), for CONFIRM_STEPS steps. If that never happens the episode aborts (nothing is released).
  h_open     only now the first arm opens: its jaw command ramps from the measured holding angle, wider by OPEN_STEP per
             step, until the jaw has settled on the command and has had zero jaw-block contact for OPEN_QUIET steps.
             That command (the measured minimum opening) is kept from then on.
  h_clear    first arm rises, then withdraws on its own side (-y), second arm holding the block still.
  transport  second arm carries the block (block-centre servo) high above the pegs to over the target peg.
  descend    slow vertical lowering centred on the peg; xy servo off once the peg is inside the block hole; the
             descent stops on first block-board contact (no pushing).
  lean       (block seated, jaws still closed) slide block+tool away from the peg along the direction that maximises the
             tool-peg hull distance (swept-hull GJK through the arm's FK/IK), limited by hole-wall slack, stopped by the wall.
  release    second arm's jaw command ramps open exactly as in h_open (measured minimum opening, settled, quiet).
  retreat    rise straight up with the jaws at the minimum opening, then move away on the +y side.
  done       hold still.   abort: hold still after a failed gate.
"""
import numpy as np

SEAT_OFFSET = -.0037          # seated block COM height relative to the goal peg z, metres unscaled (as GentlePegOracle)
XY_TOL = .0035                # m unscaled, block xy over the peg at seat (the peg through the hole bounds it at ~2.7 mm)
Z_TOL = .0012                 # m unscaled above seated height still counted as seated
V_TOL = .005                  # m/s unscaled
W_TOL = .5                    # rad/s
HOLD_STEPS = 2
DESCEND_FAST, DESCEND_SLOW, DESCEND_CREEP = .5, .12, .04
CREEP_ZONE, SLOW_ZONE = .003, .008   # m unscaled above seated height
CARRY_ABOVE = .20             # sim units: block COM height above goal peg z while carried over the board
XY_FREEZE = .115              # sim units of COM height above seat below which the xy servo is off (peg inside the hole)
CONFIRM_STEPS = 2
CONFIRM_MAX = 25
HELD_JOINT_MIN = .005         # rad: the second arm's jaw joint must be at least this far open (lobe between the jaws)
OPEN_STEP = .02               # normalised command added per step while searching (= .014 rad of jaw joint)
OPEN_QUIET = 2                # consecutive steps with zero jaw-block contact required
OPEN_SETTLE = .008            # rad: |measured joint - commanded joint| below which the jaw counts as settled
OPEN_MAX = 24
JOINT_PER_CMD = .698          # jaw joint (rad) per unit of normalised command: joint = -cmd * JOINT_PER_CMD (cmd .5 = 40 deg = .349)
RETREAT_UP = .12              # sim units straight up after release
RETREAT_SIDE = .03            # sim units of +y withdrawal after the vertical retreat
HOME_Y_FIRST = -.20           # first arm's withdrawal y
GRASP_DEPTH = 0.              # sim units the second arm grips lower on the lobe than the stock waypoint (stock covers only the top 4 mm)
LEAN_MAGS = (.007, .005, .0035, .002)   # sim units tried for the lean (1.4 .. 0.4 mm unscaled)
LEAN_WALL_MIN = .003          # sim units: hole-wall slack the lean must leave
LEAN_GAIN = .1                # normalised action magnitude while leaning
LEAN_MAX_STEPS = 10


class GentleBiPegOracle:
    def __init__(self, lean_mags=LEAN_MAGS, open_step=OPEN_STEP, retreat_up=RETREAT_UP, xy_freeze=XY_FREEZE, grasp_depth=GRASP_DEPTH):
        self.grasp_depth = grasp_depth
        self.lean_mags = tuple(lean_mags); self.open_step = open_step; self.retreat_up = retreat_up; self.xy_freeze = xy_freeze
        self.phase = 'source'
        self.hold = self.confirm = 0
        self.open_cmd = {0: 0., 1: 0.}      # jaw-open command per arm (normalised); the measured minimum opening once found
        self.opening = {}                   # measured contact-free jaw joint (rad) per arm
        self.release_info = None
        self.handover_info = None
        self.peg_info = {}
        self.lean_info = None
        self.retreat_steps = 0
        self.t_in_phase = 0
        self._ramp = None
        self.lean_dir, self.lean_L = None, 0.

    # ---- state -----------------------------------------------------------------------------------------------
    @staticmethod
    def _task(env):
        env = getattr(env, 'unwrapped', env)
        return getattr(env, 'legacy', env)

    def block_state(self, t):
        idx = t.needle_bodies['baseLink']
        q = t.robot.state.body_q.numpy()[idx]; qd = t.robot.state.body_qd.numpy()[idx]
        return q[:3].copy(), float(np.linalg.norm(qd[:3])), float(np.linalg.norm(qd[3:]))

    def seat_z(self, t):
        return float(t.goal[2]) + SEAT_OFFSET * t.SCALING

    def seated(self, t):
        s = t.SCALING
        pos, v, w = self.block_state(t)
        exy = float(np.linalg.norm(pos[:2] - t.goal[:2])); ez = float(pos[2] - self.seat_z(t))
        return (exy < XY_TOL * s and ez < Z_TOL * s and v < V_TOL * s and w < W_TOL), exy / s, ez / s, v / s, w

    def jaw_joint(self, t, arm):
        j = t.robot.measured_joints()
        return float(j[('psm_' if arm == 0 else 'psm2_') + 'tool_gripper1_joint'])

    def jaw_contact(self, t, arm):
        """(# jaws in contact with the held block, worst penetration depth), from the MuJoCo contact list.

        Block geoms carry a 1 mm (sim units .001) collision margin, so a contact entry exists, and exerts force, from
        dist < .001; "in contact" therefore means any entry, not only dist <= 0. Depth is max(0, -dist)."""
        m, d = t.robot.solver.mj_model, t.robot.solver.mj_data
        jaws = set(t._jaws[arm]); blk = t._needle_native
        touching = set(); worst = 0.
        for c in d.contact:
            bodies = [int(m.geom_bodyid[int(g)]) for g in c.geom]
            if blk in bodies:
                other = bodies[0] if bodies[1] == blk else bodies[1]
                if other in jaws:
                    touching.add(other); worst = max(worst, -float(c.dist))
        return len(touching), worst

    # ---- swept-geometry lean plan ---------------------------------------------------------------------------------
    def _hulls_at(self, t, arm, delta):
        """World vertices of each tool collision hull after the wrist moves by `delta`, via the arm's own kinematics.

        The shaft pivots about the remote centre, so roll/pitch links rotate as well as translate; translating their
        hulls would misread clearances. Returns {part: (N,3)} or None if IK fails.
        """
        from scipy.spatial.transform import Rotation
        from vantage.validation.contact_meter import _verts
        m, d = t.robot.solver.mj_model, t.robot.solver.mj_data
        prefix = ('psm', 'psm2')[arm]; kin = t.pair.kinematics[arm]
        meas = t.robot.measured_joints()
        q_cur = {n: meas[n.replace('psm_', prefix + '_', 1)] for n in t.pair.active}
        wp = t.robot.link_pose(prefix + '_tool_yaw_link')
        tgt = np.eye(4); tgt[:3, :3] = Rotation.from_quat(wp[3:]).as_matrix(); tgt[:3, 3] = wp[:3] + np.asarray(delta, float)
        ik = kin.inverse('psm_tool_yaw_link', tgt, t.pair.active, [q_cur[n] for n in t.pair.active])
        if not ik['success']: return None
        fk_new, fk_cur = kin.forward(ik['positions']), kin.forward(q_cur)
        out = {}
        for g in range(m.ngeom):
            n = m.body(int(m.geom_bodyid[g])).name
            if not n.startswith(prefix + '_' + prefix + '_tool_'): continue
            V = _verts(m, d, g)
            if V is None: continue
            link = 'psm_tool_' + n.split('_tool_')[1]
            M = fk_new[link] @ np.linalg.inv(fk_cur[link])
            out[n.split('_tool_')[1].replace('_link', '')] = V @ M[:3, :3].T + M[:3, 3]
        return out

    def _lean_plan(self, t, arm, pos):
        """(unit xy direction, magnitude) of the tool lean, chosen on swept geometry; nothing is simulated.

        For each of 24 directions x LEAN_MAGS the wrist moves with the block by `lean` in plan from the current (seated) pose.
        GJK distances to the peg (vertical cylinder radius .005, half-length .07 sim): smallest over tool hulls (what the lean
        buys) and smallest over the block's convex pieces (hole-wall slack, direction dependent: the hole is not round). A
        candidate is admissible if the wall slack stays >= LEAN_WALL_MIN; the admissible one with the largest tool clearance wins.
        """
        from vantage.validation.bipeg_meter import convex_distance
        from vantage.validation.contact_meter import _verts
        m, d = t.robot.solver.mj_model, t.robot.solver.mj_data
        goal = np.asarray(t.goal, float)
        th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        cyl = np.array([[goal[0] + .005 * np.cos(a_), goal[1] + .005 * np.sin(a_), goal[2] + z_] for a_ in th for z_ in (-.07, .07)])
        blk = [V for V in (_verts(m, d, g) for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == f'block{t.target_block}_baseLink') if V is not None]
        def score(off):
            delta = np.r_[off, 0.]
            hulls = self._hulls_at(t, arm, delta)
            tool = -9. if hulls is None else min(convex_distance(V, cyl) for V in hulls.values())
            wall = min(convex_distance(V + delta, cyl) for V in blk)
            return tool, wall
        base_tool, base_wall = score(np.zeros(2))
        best = (base_tool, np.array([0., 1.]), 0., base_wall)
        for L in self.lean_mags:
            for a_ in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                u = np.array([np.cos(a_), np.sin(a_)]); tool, wall = score(L * u)
                if wall >= LEAN_WALL_MIN and tool > best[0] + 1e-9: best = (tool, u, L, wall)
        self.peg_info.update(lean_basis='swept hull (FK/IK) GJK, at seat', predicted_tool_peg_distance_no_lean_sim=float(base_tool),
                             predicted_block_wall_slack_no_lean_sim=float(base_wall), predicted_tool_peg_distance_chosen_sim=float(best[0]),
                             predicted_block_wall_slack_chosen_sim=float(best[3]), lean_dir=best[1].tolist(), lean_sim=float(best[2]))
        return best[1], best[2]

    # ---- control helpers ----------------------------------------------------------------------------------------
    @staticmethod
    def _toward(eef, target, s, gain=.7, cap=1.):
        d = (np.asarray(target, float) - eef) / (.01 * s)
        n = np.abs(d).max()
        if n > cap: d = d / n * cap
        return d * gain

    @staticmethod
    def _act(second_pos, second_yaw, second_jaw, first_pos, first_yaw, first_jaw):
        return np.r_[second_pos, second_yaw, second_jaw, first_pos, first_yaw, first_jaw]

    def _yaw(self, obs, arm, target):
        return float(np.clip(target - obs['observation'][arm * 7 + 5], -1, 1))

    def _hold_arm(self, obs, arm, pos, yaw, s):
        o = obs['observation']
        return self._toward(o[arm * 7:arm * 7 + 3], pos, s), self._yaw(obs, arm, yaw)

    def _aim_second_at_lobe(self, t, obs):
        """Aim the second arm at the lobe's live pose (the stock waypoint is the pre-lift pose; the first arm's grasp and lift move the block)."""
        from scipy.spatial.transform import Rotation
        q = t.robot.state.body_q.numpy()[t.needle_bodies['waypoint_1']]
        self.B_hold[:2] = q[:2]
        yaw = Rotation.from_quat(q[3:]).as_euler('xyz')[2]
        eef = obs['observation'][5]
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        self.B_yaw = yaw if abs(wrap(yaw - eef)) < abs(wrap(yaw + np.pi - eef)) else wrap(yaw + np.pi)

    def _go(self, name):
        self.phase = name; self.t_in_phase = 0; self.hold = 0; self._ramp = None

    def _ramp_open(self, t, arm):
        """One step of the minimum-opening search. Returns (command, done).

        Starts at the measured holding angle, so the first command equals the grip and the jaws only widen from there. The
        jaw must have settled on the command and have had zero jaw-block contact on OPEN_QUIET consecutive steps; that
        command is the measured minimum opening and is returned unchanged afterwards.
        """
        r = self._ramp
        q = self.jaw_joint(t, arm)
        if r is None:
            r = self._ramp = {'cmd': min(.5, max(0., -q) / JOINT_PER_CMD), 'quiet': 0, 'steps': 0, 'hold_joint': q, 'q_prev': q}
            return r['cmd'], False
        r['steps'] += 1
        n, _ = self.jaw_contact(t, arm)
        tracking = abs(q - (-r['cmd'] * JOINT_PER_CMD)) < OPEN_SETTLE     # jaw has reached the commanded opening
        r['quiet'] = r['quiet'] + 1 if (n == 0 and tracking) else 0
        r['q_prev'] = q
        r['converged'] = r['quiet'] >= OPEN_QUIET
        if r['converged'] or r['steps'] > OPEN_MAX:
            if not r['converged']: r['cmd'] = .5          # no contact-free opening found: fall back to fully open
            self.opening[arm] = q
            self.open_cmd[arm] = r['cmd']
            return r['cmd'], True
        if not (n == 0 and tracking):
            # still touching, or the jaw is not at the commanded opening yet (it could close back): widen the command
            r['cmd'] = min(.5, r['cmd'] + self.open_step)
        return r['cmd'], False

    # ---- policy -----------------------------------------------------------------------------------------------
    def __call__(self, env, obs):
        t = self._task(env); s = t.SCALING
        o = obs['observation']
        B, A = 0, 1                                    # second (receiving/placing) arm, first (giving) arm
        wp = t._waypoints
        if self.phase == 'source':
            if not t._waypoints_done[4]:
                return np.asarray(t.get_oracle_action(obs), float)
            self.B_hold = wp[5][0:3].copy() - np.r_[0., 0., self.grasp_depth]; self.B_yaw = wp[5][3]
            self.A_hold = wp[5][5:8].copy(); self.A_yaw = wp[5][8]
            self._aim_second_at_lobe(t, obs)
            self._go('h_descend')
        self.t_in_phase += 1
        pos, v, w = self.block_state(t)
        goal = np.asarray(t.goal, float)
        Ap, Ay = self._hold_arm(obs, A, self.A_hold, self.A_yaw, s)
        Bp, By = self._hold_arm(obs, B, self.B_hold, self.B_yaw, s)
        gripA = -.5
        ph = self.phase

        if ph == 'h_descend':
            self._aim_second_at_lobe(t, obs); Bp, By = self._hold_arm(obs, B, self.B_hold, self.B_yaw, s)
            if np.linalg.norm(self.B_hold - o[0:3]) < .004: self._go('h_close')
            return self._act(Bp, By, .5, Ap, Ay, gripA)
        if ph == 'h_close':
            if self.t_in_phase >= 2: self._go('h_confirm'); self._last_jaw = None
            return self._act(Bp, By, -.5, Ap, Ay, gripA)
        if ph == 'h_confirm':
            n, depth = self.jaw_contact(t, B); jj = self.jaw_joint(t, B)
            steady = self._last_jaw is not None and abs(jj - self._last_jaw) < .004
            self._last_jaw = jj
            self.confirm = self.confirm + 1 if (n == 2 and steady and -jj > HELD_JOINT_MIN) else 0
            if self.confirm >= CONFIRM_STEPS:
                self.handover_info = {'second_jaws_touching': n, 'second_jaw_joint': jj, 'steps_to_confirm': self.t_in_phase,
                                      'second_contact_depth': depth, 'confirmed': True}
                self._go('h_open')
            elif self.t_in_phase > CONFIRM_MAX:
                self.handover_info = {'confirmed': False, 'second_jaws_touching': n, 'second_jaw_joint': jj}
                self._go('abort')
            return self._act(Bp, By, -.5, Ap, Ay, gripA)
        if ph == 'h_open':
            cmd, done = self._ramp_open(t, A)
            if done:
                self.handover_info.update(first_opening_joint=self.opening[A], first_open_cmd=self.open_cmd[A],
                                          first_holding_joint=self._ramp['hold_joint'], first_open_steps=self._ramp['steps'], open_converged=self._ramp['converged'], first_open_converged=self._ramp['converged'],
                                          second_joint_after_first_open=self.jaw_joint(t, B))
                self._go('h_clear')
            return self._act(Bp, By, -.5, Ap, Ay, cmd)
        if ph == 'h_clear':
            up = np.r_[self.A_hold[:2], self.A_hold[2] + .08]
            if self.t_in_phase <= 6 and o[A * 7 + 2] < up[2] - .01:
                tgt = up
            else:
                tgt = np.r_[self.A_hold[0], HOME_Y_FIRST, up[2]]
                if o[A * 7 + 1] < HOME_Y_FIRST + .03: self._go('transport')
            return self._act(Bp, By, -.5, self._toward(o[7:10], tgt, s), Ay, self.open_cmd[A])
        # first arm parked
        Ap = self._toward(o[7:10], np.r_[self.A_hold[0], HOME_Y_FIRST, self.A_hold[2] + .08], s)
        gA = self.open_cmd[A]
        if ph == 'transport':
            d = np.r_[goal[:2] - pos[:2], goal[2] + CARRY_ABOVE - pos[2]]
            cmd = d / (.01 * s); n = np.abs(cmd).max()
            if n > 1: cmd = cmd / n
            if np.linalg.norm(d[:2]) < .003 * s and abs(d[2]) < .003 * s: self._go('descend')
            return self._act(cmd * .7, 0., -.5, Ap, Ay, gA)
        if ph == 'descend':
            ok, exy, ez, vv, ww = self.seated(t)
            height = pos[2] - self.seat_z(t)
            speed = DESCEND_CREEP if height < CREEP_ZONE * s else DESCEND_SLOW if height < SLOW_ZONE * s else DESCEND_FAST
            dz = -min(speed, max(.004, height / (.01 * s) * .5))
            if ez < Z_TOL: dz = 0.                     # first block-board contact: stop, never push
            self.hold = self.hold + 1 if ok else 0
            if self.hold >= HOLD_STEPS:
                self.release_info = {'xy_err_m': exy, 'height_above_seated_m': ez, 'speed_m_s': vv, 'ang_speed': ww,
                                     'second_jaw_joint': self.jaw_joint(t, B)}
                self._go('lean'); self.lean_dir = None
                return self._act(np.zeros(3), 0., -.5, Ap, Ay, gA)
            xy = np.zeros(2) if height < self.xy_freeze else np.clip((goal[:2] - pos[:2]) / (.01 * s), -.3, .3)
            return self._act(np.r_[xy, dz], 0., -.5, Ap, Ay, gA)
        if ph == 'lean':
            if self.lean_dir is None:
                self.lean_dir, self.lean_L = self._lean_plan(t, B, pos)
                self._lean0 = pos[:2].copy(); self._lean_prog = []
            moved = float(np.dot(pos[:2] - self._lean0, self.lean_dir))
            self._lean_prog.append(moved)
            stalled = len(self._lean_prog) >= 3 and self._lean_prog[-1] - self._lean_prog[-3] < .0005 and moved > .001
            if self.lean_L <= 0 or moved >= self.lean_L or stalled or self.t_in_phase > LEAN_MAX_STEPS:
                self.lean_info = {'planned_sim': float(self.lean_L), 'moved_sim': moved, 'steps': self.t_in_phase, 'stalled_on_wall': bool(stalled)}
                self._go('release')
                return self._act(np.zeros(3), 0., -.5, Ap, Ay, gA)
            return self._act(np.r_[self.lean_dir * LEAN_GAIN, 0.], 0., -.5, Ap, Ay, gA)
        if ph == 'release':
            cmd, done = self._ramp_open(t, B)
            if done:
                ok, exy, ez, vv, ww = self.seated(t)
                self.release_info.update(second_opening_joint=self.opening[B], second_open_cmd=self.open_cmd[B],
                                         second_holding_joint=self._ramp['hold_joint'], open_steps=self._ramp['steps'], open_converged=self._ramp['converged'],
                                         seated_after_open=bool(ok), xy_after_open_m=exy, height_after_open_m=ez)
                self._go('retreat'); self._up0 = None
            return self._act(np.zeros(3), 0., cmd, Ap, Ay, gA)
        if ph == 'retreat':
            self.retreat_steps += 1
            if self._up0 is None: self._up0 = float(o[2]); self._y0 = float(o[1])
            rising = o[2] < self._up0 + self.retreat_up
            cmd = np.r_[0., 0., .5] if rising else np.r_[0., .5, 0.]
            if not rising and (o[1] > self._y0 + RETREAT_SIDE or self.t_in_phase > 40): self._go('done')
            return self._act(cmd, 0., self.open_cmd[B], Ap, Ay, gA)
        return self._act(np.zeros(3), 0., self.open_cmd[B], Ap, Ay, gA)   # done / abort

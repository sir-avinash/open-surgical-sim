"""Gentle closed-loop oracle for PegTransfer-v0 (original oracle left untouched).

The source oracle opens the jaws at hover height above the target peg, so the
block falls onto it. This variant keeps the source grasp/lift waypoints, then:
  TRANSPORT  carry the block above the target peg, servoing block xy on the goal
  DESCEND    lower slowly, xy servoed on the block's own measured position
  HOLD       release only once the simulator state says the block is seated
  LEAN       slide the seated block (jaws still closed) away from the jaw that sits next to the
             peg until the peg touches the far wall of the block's hole; this buys the jaw that
             swings toward the peg clearance for its opening arc (measured: with the block
             centred, that jaw's tip sweeps ~1 mm into the peg while opening)
  RELEASE    zero-motion jaw opening; wait for both jaw angles to stop moving
  RETREAT    straight up, slowly, jaws open and clear of block and peg
The env's jaw command is binary (closed / 40 deg), so the opening cannot be limited to 'just
enough'; the clearance is made by the lean instead.
Seated = block xy over the target peg, block centre-of-mass within SEAT_TOL of the
seated height, block linear and angular speed below limits, for HOLD_STEPS steps.
Success is never computed here; the env's own `is_success` is the judge.
"""
import numpy as np

# Seated block COM height relative to the goal peg z, unscaled metres. Measured: a block resting
# on the peg/board after the source oracle's release sits at goal_z - 0.0185 sim units (= -0.0037 m).
SEAT_OFFSET = -.0037
XY_TOL = .0015       # metres (unscaled) block-xy tolerance for "over the peg"
Z_TOL = .0006        # metres (unscaled) above seated height still counted as seated
V_TOL = .005         # m/s (unscaled) block linear speed
W_TOL = .5           # rad/s block angular speed
HOLD_STEPS = 2
STALL_Z_TOL = .002   # metres (unscaled): a block that stopped descending within this of seated is resting on the board
STALL_STEPS = 4
STALL_DZ = .0002     # metres (unscaled) per step counted as 'not descending'
DESCEND_FAST = .5    # normalised action magnitude far above the peg
DESCEND_SLOW = .12   # normalised action magnitude in the final stage
DESCEND_CREEP = .04  # normalised action magnitude in the last few millimetres
CREEP_ZONE = .003    # metres (unscaled) above seated height where creeping starts
SLOW_ZONE = .008     # metres (unscaled) above seated height where slow descent starts
HOVER_ABOVE = .032   # metres (unscaled) above seated height for transport
LEAN_MAX = .0022     # metres (unscaled) block slide away from the peg-side jaw (hole clearance to the peg measured ~2.9 mm, jaw-tip sweep ~2 mm)
LEAN_STALL = .00005  # metres (unscaled) per step of progress below which the lean counts as stopped by the peg
LEAN_GAIN = .10      # normalised action magnitude while leaning
LEAN_MAX_STEPS = 8
JAW_OPEN_Q = .33     # rad: both jaw joints beyond this = open (limit is .349)
JAW_SETTLED_DQ = .003  # rad per step: jaw angle change below this = settled
OPEN_MIN_STEPS = 2
OPEN_MAX_STEPS = 8
RETREAT_SPEED = .3   # normalised action magnitude (3 mm of tool travel per step)
RETREAT_STEPS = 12   # 36 mm of straight rise


class GentlePegOracle:
    def __init__(self, seat_offset=None):
        self.seat_offset = SEAT_OFFSET if seat_offset is None else seat_offset
        self.phase = 'source'
        self.hold = 0
        self.open_steps = 0
        self.retreat_steps = 0
        self.stall = 0
        self.zs = []
        self.settling = False
        self.lean_dir = None
        self.lean_start = None
        self.lean_steps = 0
        self.lean_prog = []
        self.lean_info = None
        self.prev_jaw = None
        self.RETREAT_STEPS = RETREAT_STEPS
        self.release_info = None
        self.log = []

    # --- state access (simulator state, never demonstration data) -----------
    @staticmethod
    def _task(env):
        env = getattr(env, 'unwrapped', env)
        return getattr(env, 'legacy', env)

    def block_state(self, env):
        task = self._task(env)
        idx = task.needle_bodies['baseLink']
        q = task.robot.state.body_q.numpy()[idx]
        qd = task.robot.state.body_qd.numpy()[idx]
        return q[:3].copy(), float(np.linalg.norm(qd[:3])), float(np.linalg.norm(qd[3:]))

    def seat_z(self, env):
        return float(self._task(env).goal[2]) + self.seat_offset * self._task(env).SCALING

    def seated(self, env):
        task = self._task(env); s = task.SCALING
        pos, v, w = self.block_state(env)
        exy = float(np.linalg.norm(pos[:2] - task.goal[:2]))
        ez = float(pos[2] - self.seat_z(env))
        ok = exy < XY_TOL * s and ez < Z_TOL * s and v < V_TOL * s and w < W_TOL
        return ok, exy / s, ez / s, v / s, w

    # --- policy -------------------------------------------------------------
    def __call__(self, env, observation):
        task = self._task(env); s = task.SCALING
        eef = np.asarray(observation['observation'][:3], float)
        yaw_err = 0.
        pos, v, w = self.block_state(env)
        if self.phase == 'source':
            if any(wp is not None for wp in task._waypoints[:4]):
                return np.asarray(task.get_oracle_action(observation), float)
            self.phase = 'transport'
        goal_xy = task.goal[:2]
        seat = self.seat_z(env)
        # EEF correction so the block (not the EEF) lands over the goal peg.
        d_xy = goal_xy - pos[:2]
        grip = -.5
        if self.phase == 'transport':
            hover = seat + HOVER_ABOVE * s
            d = np.r_[d_xy, hover - pos[2]]
            n = np.abs(d / (.01 * s)).max()
            cmd = d / (.01 * s)
            if n > 1: cmd = cmd / n
            act = np.r_[cmd * .7, 0., grip]
            if np.linalg.norm(d_xy) < XY_TOL * 2 * s and abs(hover - pos[2]) < .003 * s:
                self.phase = 'descend'
            return act
        if self.phase == 'descend':
            ok, exy, ez, vv, ww = self.seated(env)
            self.zs.append(float(pos[2]))
            if not ok and len(self.zs) > STALL_STEPS:
                z = self.zs[-STALL_STEPS - 1:]
                stalled = (max(z) - min(z)) < STALL_DZ * s * STALL_STEPS
                near = stalled and exy < XY_TOL and ez < STALL_Z_TOL
                ok = near and vv < V_TOL and ww < W_TOL
                self.settling = near and not ok   # stop pushing so contact jitter can die out
            else:
                self.settling = False
            self.log.append((exy, ez, vv, ww))
            height = pos[2] - seat
            speed = (DESCEND_CREEP if height < CREEP_ZONE * s else
                     DESCEND_SLOW if height < SLOW_ZONE * s else DESCEND_FAST)
            # P-limited so the last millimetres arrive slowly
            dz = -min(speed, max(.02, height / (.01 * s) * .5))
            if ok:
                self.hold += 1
            else:
                self.hold = 0
            if self.hold >= HOLD_STEPS:
                self.phase = 'lean'
                self.release_info = {'xy_err': exy, 'height_above_seated': ez, 'speed': vv, 'ang_speed': ww}
                return np.r_[0., 0., 0., 0., grip]
            if self.hold > 0 or self.settling:
                dz = 0.  # seated: stop pushing, wait for velocity to settle
            xy = np.zeros(2) if self.settling else np.clip(d_xy / (.01 * s), -.3, .3)
            return np.r_[xy, dz, 0., grip]
        if self.phase == 'lean':
            # Block is seated and the jaws still hold it. Slide it away from the peg-side jaw.
            if self.lean_dir is None:
                self.lean_dir = self._lean_direction(env)
                self.lean_start = pos[:2].copy()
            moved = float(np.dot(pos[:2] - self.lean_start, self.lean_dir)) / s
            self.lean_prog.append(moved)
            self.lean_steps += 1
            stalled = (len(self.lean_prog) >= 3 and self.lean_prog[-1] - self.lean_prog[-3] < 2 * LEAN_STALL
                       and self.lean_prog[-1] > 0.0005)
            if moved >= LEAN_MAX or stalled or self.lean_steps > LEAN_MAX_STEPS:
                self.lean_info = {'moved_m': moved, 'steps': self.lean_steps, 'stalled_on_peg': bool(stalled)}
                self.phase = 'release'
                return np.r_[0., 0., 0., 0., grip]
            return np.r_[self.lean_dir * LEAN_GAIN, 0., 0., grip]
        if self.phase == 'release':
            # Open with zero motion; wait until both jaw angles are open and no longer changing.
            self.open_steps += 1
            q = self._jaw_q(env)
            settled = (self.prev_jaw is not None and np.abs(q - self.prev_jaw).max() < JAW_SETTLED_DQ
                       and np.abs(q).min() > JAW_OPEN_Q)
            self.prev_jaw = q
            if (self.open_steps >= OPEN_MIN_STEPS and settled) or self.open_steps >= OPEN_MAX_STEPS:
                self.phase = 'retreat'
            return np.r_[0., 0., 0., 0., .5]
        # retreat: straight up along world z (the jaw axis), jaws open
        self.retreat_steps += 1
        if self.retreat_steps > self.RETREAT_STEPS:
            return np.r_[0., 0., 0., 0., .5]
        return np.r_[0., 0., RETREAT_SPEED, 0., .5]

    @staticmethod
    def _jaw_q(env):
        j = GentlePegOracle._task(env).robot.measured_joints()
        return np.array([j['psm_tool_gripper1_joint'], j['psm_tool_gripper2_joint']], float)

    def _lean_direction(self, env):
        """Horizontal unit vector (world) along the jaw-opening axis pointing away from the peg.

        The jaws open in opposite directions along the tool-yaw-link x axis; the peg sits closer to
        one of them, so slide the block the other way (peg moves toward the far wall of the hole)."""
        from scipy.spatial.transform import Rotation
        task = self._task(env)
        pose = task.robot.link_pose('psm_tool_yaw_link')
        ax = Rotation.from_quat(pose[3:]).as_matrix()[:, 0].copy()
        ax[2] = 0.; ax /= np.linalg.norm(ax)
        side = float(np.dot(task.goal[:2] - pose[:2], ax[:2]))
        return -np.sign(side) * ax[:2]

    def release_commanded(self):
        return self.phase in ('release', 'retreat')  # (lean keeps the jaws closed)

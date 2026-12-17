"""Physics rollouts of the seven toy-dataset tasks with the closed-loop oracles; every 24 ticks (10 Hz) a snapshot is stored for rendering/labels.

`run_rollout(task, seed, rdraw)` returns a `Rollout`. Physics is Newton + CPU MuJoCo (rigid tasks) and Newton VBD on cuda (GrapePeel); no Isaac is needed.
The oracle decides once per action (48 ticks = 0.2 s); frames are taken every 24 ticks, so T = 2A + 1 frames for A actions.
"""
import os, sys, time
import numpy as np
from scipy.spatial.transform import Rotation
from . import config as C
from . import randomize as RZ

S = 5.0


class Snap:
    """Frame snapshots of one rollout."""
    def __init__(self):
        self.body_q, self.tool, self.grip_state, self.grip_target, self.joints, self.soft = [], [], [], [], [], []

    def __len__(self):
        return len(self.body_q)


class Rollout:
    def __init__(self, task, seed, rdraw):
        self.task, self.seed, self.rdraw = task, seed, rdraw
        self.snap = Snap()
        self.actions = []      # per action: raw oracle command
        self.succ_boundary = []  # per action: env predicate after the action
        self.env = None; self.te = None; self.meta = {}; self.success_strict = False; self.ok = False; self.error = None


ALL_FIXES = ('pp_lift', 'np_lift', 'rg_trim', 'rg_stop_first', 'gp_vbd', 'gp_tear', 'bp_stall', 'gp_contain', 'bp_slowopen')
DEFAULT_FIXES = ('pp_lift', 'np_lift', 'rg_trim', 'rg_stop_first', 'gp_tear', 'bp_stall', 'gp_contain')   # what `--fixes default` selects (gp_vbd was falsified: not included; bp_slowopen is a trial option)     # harness options; the empty set runs the oracles exactly as validated


def parse_fixes(spec):
    if spec in (None, '', 'none'): return frozenset()
    if spec == 'all': return frozenset(ALL_FIXES)
    if spec == 'default': return frozenset(DEFAULT_FIXES)
    f = frozenset(x for x in spec.split(',') if x)
    bad = f - set(ALL_FIXES)
    if bad: raise ValueError(f'unknown fixes {sorted(bad)}')
    return f


def _prefixes(task):
    return ['psm'] if C.N_TOOLS[task] == 1 else ['psm', 'psm2']


class Recorder:
    def __init__(self, task, te, grape=False):
        self.task, self.te, self.snap, self.pre = task, te, Snap(), _prefixes(task)
        self.count = 0; self.grape = grape
        if not grape:
            self.orig = te.robot.step
            te.robot.step = self._step
        else:
            te.frame_hook = self.snapshot

    def _step(self, *a, **k):
        out = self.orig(*a, **k)
        self.count += 1
        if self.count % C.TICKS_PER_FRAME == 0:
            self.snapshot()
        return out

    def snapshot(self):
        te, r = self.te, self.te.robot
        s = self.snap
        s.body_q.append(r.state.body_q.numpy().astype(np.float32).copy())
        tool, gs, gt, jj = [], [], [], []
        q = r.measured_joints()
        for p in self.pre:
            pose = np.asarray(r.link_pose(p + '_tool_tip_link'), np.float64)       # float64 from the source (float32 would break the exact h5 round trip)
            tool.append(np.r_[pose[:3] / S * 1000., pose[3:7]])
            g1, g2 = q[p + '_tool_gripper1_joint'], q[p + '_tool_gripper2_joint']
            gs.append(np.degrees(-g1 + g2))
            t1, t2 = r.target[r.coordinates[p + '_tool_gripper1_joint']], r.target[r.coordinates[p + '_tool_gripper2_joint']]
            gt.append(np.degrees(-t1 + t2))
            jj.append([q[p + n] for n in JOINT_SUFFIX])
        s.tool.append(np.array(tool)); s.grip_state.append(gs); s.grip_target.append(gt); s.joints.append(np.array(jj))
        if self.grape:
            s.soft.append((te.grape_pos().astype(np.float32).copy(), te.flap_pos().astype(np.float32).copy()))

    def close(self):
        if not self.grape:
            if self.te.robot is not None:
                self.te.robot.step = self.orig
        else:
            self.te.frame_hook = None


JOINT_SUFFIX = ['_yaw_joint', '_pitch_end_joint', '_main_insertion_joint', '_tool_roll_joint', '_tool_pitch_joint', '_tool_yaw_joint']


def preroll(task, env, te, rdraw):
    """Tool start randomization: physically actuated actions through the env's own controller (workspace-clipped), before frame 0."""
    pre = np.array(rdraw['tool_start']['preroll_xyz_action_units'])
    if os.environ.get('TOY_NO_PREROLL'):
        return None
    n = C.N_TOOLS[task]
    obs = None
    q = te.robot.measured_joints()
    # keep each jaw as it is at reset: a tool that starts closed (e.g. holding the needle) must keep its closing command (0 would release its weld)
    jaw = [(rdraw['tool_start']['jaw_cmd'] if np.degrees(-q[p + '_tool_gripper1_joint'] + q[p + '_tool_gripper2_joint']) > 10. else -1.)
           for p in _prefixes(task)]
    rdraw['tool_start']['jaw_cmd_used'] = jaw
    for k in range(pre.shape[0]):
        a = np.zeros(C.ACTION_DIM[task])
        for arm in range(n):
            a[arm * 5:arm * 5 + 3] = pre[k, arm]
            a[arm * 5 + 4] = jaw[arm]
        obs, _, _, _ = env.step(a)
    if hasattr(te, 'elapsed_steps'):
        te.elapsed_steps = 0
    return obs


def _jacobian(task, te, q_meas, scale=S):
    """(n,6,6) world-frame Jacobian of [tip position mm, rotvec deg] w.r.t. the 6 arm joints (rad; the prismatic insertion column is per sim length)."""
    n = C.N_TOOLS[task]
    out = np.zeros((n, 6, 6))
    for arm in range(n):
        if hasattr(te, 'pair'): kin = te.pair.kinematics[arm]
        elif isinstance(te.kinematics, (list, tuple)): kin = te.kinematics[arm]
        else: kin = te.kinematics
        names = ['psm' + s for s in JOINT_SUFFIX]
        pre = _prefixes(task)[arm]
        base = np.array([q_meas[arm][i] for i in range(6)])
        def fk(qv):
            T = kin.forward(dict(zip(names, qv)))['psm_tool_tip_link']
            return T
        T0 = fk(base)
        for j in range(6):
            eps = 1e-4 * (scale if j == 2 else 1.)
            qp = base.copy(); qp[j] += eps
            T1 = fk(qp)
            out[arm, :3, j] = (T1[:3, 3] - T0[:3, 3]) / scale * 1000. / (eps if j != 2 else eps / scale * 1.)  # mm per rad (or per sim length / scale)
            out[arm, 3:, j] = np.degrees(Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec()) / eps
        out[arm, :3, 2] = (fk(base + np.eye(6)[2] * 1e-4)[:3, 3] - T0[:3, 3]) / scale * 1000. / 1e-4  # mm of tip travel per unit joint value (sim length)
    return out


def compute_jac(task, te, snap):
    n = C.N_TOOLS[task]
    jac = np.zeros((len(snap), n, 6, 6), np.float32)
    for t in range(len(snap)):
        jac[t] = _jacobian(task, te, snap.joints[t])
    return jac


# ---------------------------------------------------------------- strict rigid tasks (Peg, BiPeg, PickAndPlace): the Rule C `run_episode` (`vantage.validation.rigid_strict`)
def rigid_module():
    from vantage.validation import rigid_strict
    return rigid_strict


class BiPegStallAccept:
    """Option `bp_stall` (dataset harness; the task and the oracles are untouched).

    The stock BiPeg waypoint test needs |yaw error| < 2 deg on both arms besides the position test. After a jaw closes on the block the block can hold the tool yaw a few degrees off
    for good (measured ep 2: -4.09 deg for 240 actions, position error 2.6 mm), so the waypoint never completes. This wrapper marks the current waypoint done when both arms satisfy the
    stock POSITION test, the yaw test fails, the yaw error of the failing arm(s) changed by less than BIPEG_STALL_YAW_DEG over the last 3 actions and at least 4 actions were spent on it.
    It only advances the script; it moves nothing.
    """
    def __init__(self, pol):
        object.__setattr__(self, '_pol', pol); object.__setattr__(self, '_hist', []); object.__setattr__(self, '_wp', -1); object.__setattr__(self, 'accepted', [])

    def __call__(self, env, obs):
        te = rigid_module().task_env(env)
        if getattr(self._pol, 'phase', None) == 'source' and not te._waypoints_done[4]:
            i = next((k for k, d in enumerate(te._waypoints_done) if not d), None)
            if i is not None:
                if i != self._wp:
                    self._hist.clear(); object.__setattr__(self, '_wp', i)
                w = te._waypoints[i]; o = obs['observation']; S_ = te.SCALING
                pos_ok, yaw_err = [], []
                for arm in range(2):
                    a, oo = arm * 5, arm * 7
                    delta = (w[a:a + 3] - o[oo:oo + 3]) / .01 / S_
                    if np.abs(delta).max() > 1: delta = delta / np.abs(delta).max()
                    delta = delta * .7
                    pos_ok.append(np.linalg.norm(delta) * .01 / .7 < .002)
                    yaw_err.append(float(np.degrees(np.clip(w[a + 3] - o[oo + 5], -1, 1))))
                self._hist.append(yaw_err)
                if all(pos_ok) and any(abs(y) >= 2. for y in yaw_err) and len(self._hist) >= 4:
                    h = np.array(self._hist[-4:])
                    bad = [k for k in range(2) if abs(h[-1, k]) >= 2.]
                    if all(np.ptp(h[-3:, k]) < C.BIPEG_STALL_YAW_DEG for k in bad):
                        te._waypoints_done[i] = True; self.accepted.append(dict(wp=i, yaw_err_deg=yaw_err, actions_on_wp=len(self._hist)))
        return self._pol(env, obs)

    def __getattr__(self, k):
        return getattr(self._pol, k)

    def __setattr__(self, k, v):
        setattr(self._pol, k, v)


class PolProxy:
    def __init__(self, pol, log):
        self._pol, self._log = pol, log

    def __call__(self, env, obs):
        a = np.asarray(self._pol(env, obs), float)
        self._log.append(a.copy())
        return a

    def __getattr__(self, k):
        return getattr(self._pol, k)

    def __setattr__(self, k, v):
        if k in ('_pol', '_log'):
            object.__setattr__(self, k, v)
        else:
            setattr(self._pol, k, v)


def run_strict_rigid(task, seed, rdraw, scratch, fixes=frozenset()):
    R = rigid_module()
    ro = Rollout(task, seed, rdraw)
    orig_build = R.build
    holder = {}

    def build(t, sd, mode, cap):
        os.environ['BIPEG_DWELL'] = '3'
        env, obs, pol, fin = orig_build(t, sd, mode, cap)
        if t == 'bipeg' and 'bp_slowopen' in fixes:
            pol.open_step = C.BIPEG_OPEN_STEP
        if t == 'bipeg' and 'bp_stall' in fixes:
            pol = BiPegStallAccept(pol)
            holder['stall'] = pol
        if t == 'pickplace' and 'pp_lift' in fixes:
            pol.LIFT_VZ = C.PICKPLACE_LIFT_VZ         # instance override of the class default (.6)
        te = R.task_env(env)
        rec = {}
        rec['physics'] = RZ.apply_rigid_physics(te, rdraw['physics'], RZ.object_bodies_of(task, te))
        obs2 = preroll(task, env, te, rdraw)
        obs = obs2 if obs2 is not None else obs
        recorder = Recorder(task, te)
        recorder.snapshot()
        succ = []
        orig_step = env.step

        def step(a):
            out = orig_step(a)
            succ.append(bool(out[3].get('is_success', False)))
            return out
        env.step = step
        holder['close'] = env.close
        env.close = lambda: None      # the render needs the live Newton model after run_episode; closed later by the caller
        holder.update(env=env, te=te, recorder=recorder, succ=succ, pol=pol, phys=rec['physics'])
        proxy = PolProxy(pol, ro.actions)
        return env, obs, proxy, fin
    R.build = build
    try:
        rec = R.run_episode(task, seed, 'strict', 10., scratch, f'toy_{task}')
    finally:
        R.build = orig_build
    holder['recorder'].close()
    ro.snap = holder['recorder'].snap; ro.env, ro.te = holder['env'], holder['te']
    ro.succ_boundary = holder['succ']
    ro.success_strict = bool(rec['success_strict'])
    ro.meta = {'physics_readback': holder['phys'], 'ruleC': {k: rec.get(k) for k in ('success_strict', 'success_env_last', 'first_success', 'steps', 'finished', 'phase_final',
               'drop', 'meter_pass', 'uncaused_ticks', 'uncaused_pct', 'jaw_over_weld_force', 'carry_max_loss_ticks', 'retreat_penetration_mm_SI', 'ticks', 'seconds')},
               'error': rec.get('error')}
    ro.ok = len(ro.snap) == 2 * len(ro.actions) + 1
    if 'stall' in holder:
        ro.meta['bipeg_stall_accepted'] = holder['stall'].accepted
    return ro


# ---------------------------------------------------------------- the other four tasks (their own predicates)
DIVERGE_BOUND = 10.0     # scene units: a flap / grape particle farther than this from the origin (the scene spans ~4) means the VBD state has diverged


def _contain_grape(ro, first):
    """Option `gp_contain` (the cause is not fixed: containment only): the VBD flap can diverge. Detect the first frame whose flap / grape particles are non-finite or beyond DIVERGE_BOUND,
    truncate the episode to the last whole action before it, and force the strict flag to False (a diverged rollout is not a success even if the latched predicate was reached earlier)."""
    bad = None
    for t, (g, f) in enumerate(ro.snap.soft):
        if not (np.isfinite(g).all() and np.isfinite(f).all()) or np.abs(g).max() > DIVERGE_BOUND or np.abs(f).max() > DIVERGE_BOUND:
            bad = t; break
    if bad is None and 'diverged' not in ro.meta:
        return
    if bad is not None:
        a_keep = max((bad - 1) // 2, 0)
        ro.meta.setdefault('diverged', dict(action=a_keep, why='flap/grape particles non-finite or out of bounds'))
        ro.meta['diverged']['first_bad_frame'] = bad
    else:
        a_keep = len(ro.actions)
    sn = ro.snap
    for k in ('body_q', 'tool', 'grip_state', 'grip_target', 'joints', 'soft'): setattr(sn, k, getattr(sn, k)[:2 * a_keep + 1])
    ro.actions = ro.actions[:a_keep]; ro.succ_boundary = ro.succ_boundary[:a_keep]
    ro.meta['diverged']['actions_kept'] = a_keep
    ro.diverged = True


class RegraspTipTrim:
    """Closed-loop wrist trim for NeedleRegraspBluntTipUp (option `rg_trim`; dataset harness only, the task and its oracle are untouched).

    After the oracle's last waypoint is done and the predicate is not satisfied because the needle sits more than TIP_UP_MAX_DEG off vertical (the 90 degree turn is open loop and the needle
    pose in the jaws varies with friction / mass), the held needle is rotated the shortest rotation taking the measured tip direction t to +z,
    by re-opening the final waypoint with that extra rotation of the tool-2 wrist about its tip. At most 3 trims, each clipped to +-25 deg.
    (Trial 1 rotated about the world x axis by atan2(t_y, t_z): ep 4 measured psi = 0.6, 0.005, -0.01 deg, the 15.3 deg error is the x component, so trial 2 rotates about the axis t x z, the shortest rotation taking t to +z.)
    """
    def __init__(self, env, policy):
        self.env, self.policy, self.n_trim, self.idle, self.log = env, policy, 0, 0, []

    def __call__(self, obs):
        from vantage.tasks import needle_regrasp_blunt_tipup as RG
        e = self.env
        act = self.policy(obs)
        if all(e._wp_done):
            self.idle += 1
            m = e.measure()
            if self.idle >= 2 and m['tip_up_deg'] > RG.TIP_UP_MAX_DEG and self.n_trim < 3 and e._hold == 0:
                t = e.tip_dir(); ax = np.cross(t, [0., 0., 1.]); ang = float(np.arccos(np.clip(t[2], -1, 1)))
                psi = float(min(ang, np.radians(25)))
                k = len(e._waypoints) - 1
                R_new = Rotation.from_rotvec(ax / max(np.linalg.norm(ax), 1e-9) * psi) * e._targets[k]
                eul = R_new.as_euler('xyz')
                wp = e._waypoints[k].copy()
                wp[5:8] = e._wrist(1, e.robot.link_pose('psm2_tool_tip_link')[:3], eul[1], eul); wp[8] = eul[1]
                e._waypoints[k] = wp; e._locks[k] = eul; e._targets[k] = R_new; e._wp_done[k] = False
                self.n_trim += 1; self.idle = 0
                self.log.append(dict(tip_up_deg=float(m['tip_up_deg']), psi_deg=float(np.degrees(psi))))
                act = self.policy(obs)
        return act


def run_generic(task, seed, rdraw, fixes=frozenset()):
    ro = Rollout(task, seed, rdraw)
    ph = rdraw['physics']
    if task == 'needlepick':
        from vantage.tasks.needle_pick_centre import NeedlePickCentre
        env = NeedlePickCentre(seed=seed); obs = env.reset(seed=seed); te = env
        if 'np_lift' in fixes:
            env.oracle.LIFT_CMD = C.NEEDLEPICK_LIFT_CMD
        policy = lambda o: env.get_oracle_action(o); maxa = env.max_episode_steps
    elif task == 'regrasp':
        from vantage.tasks.needle_regrasp_blunt_tipup import NeedleRegraspBluntTipUp
        from surgical_sim.tasks.oracle import oracle_action
        env = NeedleRegraspBluntTipUp(seed=seed); obs = env.reset(seed=seed); te = env
        policy = lambda o: oracle_action(env, o); maxa = env.max_episode_steps
        if 'rg_trim' in fixes:
            policy = RegraspTipTrim(env, policy)
    elif task == 'rings':
        from vantage.tasks.needle_rings_regrasp_v3 import NeedleRingsRegraspV3
        env = NeedleRingsRegraspV3(seed, target_ring=C.RINGS_TARGET_RING); obs = env.reset(seed=seed); te = env
        ro.meta['target_ring'] = int(env.target_ring_id()); rdraw['target_ring'] = int(env.target_ring_id())
        policy = lambda o: env.get_oracle_action(o); maxa = 420
    elif task == 'grape':
        from vantage.tasks.grape_peel import GrapePeel
        # tool start: GrapePeel takes its own READY_POSE parameter; extra pre-roll steps change the validated settle timeline (measured: neutral + 2 zero pre-roll actions fails)
        off = np.array(rdraw['tool_start']['preroll_xyz_action_units']).sum(0) * 0.01 * S       # same total displacement as the pre-roll of the other tasks
        ready = tuple(tuple(np.array(r) + off[i]) for i, r in enumerate(GrapePeel.READY_POSE))
        rdraw['tool_start']['grape_ready_pose'] = [list(map(float, r)) for r in ready]
        ov = RZ.grape_overrides(ph)
        if 'gp_vbd' in fixes:
            ov['VBD'] = dict(GrapePeel.VBD, iterations=C.GRAPE_VBD_ITERS)
        env = GrapePeel(seed=seed, READY_POSE=ready, **ov); obs = env._get_obs(); te = env
        if 'gp_tear' in fixes:
            from vantage.tasks import grape_peel as GPM
            GPM.GrapePeelOracle.TEAR_CATCHUP = C.GRAPE_TEAR_CATCHUP
        policy = lambda o: env.get_oracle_action(o); maxa = env.max_episode_steps
    else:
        raise ValueError(task)
    if task != 'grape':
        ro.meta['physics_readback'] = RZ.apply_rigid_physics(te, ph, RZ.object_bodies_of(task, te))
    else:
        ro.meta['physics_readback'] = {'GRAPE': {k: env.GRAPE[k] for k in ('k_mu', 'k_lambda', 'k_damp')}, 'FLAP': {k: env.FLAP[k] for k in ('tri_ke', 'tri_ka', 'tri_kd')}}
    if task != 'grape':
        obs2 = preroll(task, env, te, rdraw)
        obs = obs2 if obs2 is not None else obs
    rec = Recorder(task, te, grape=(task == 'grape'))
    rec.snapshot()
    first = None; extra = 0; info = {}
    t0 = time.time()
    for a_i in range(maxa):
        act = np.asarray(policy(obs), float)
        if task == 'grape' and 'gp_contain' in fixes and not np.isfinite(act).all():
            ro.meta['diverged'] = dict(action=a_i, why='non-finite oracle action (flap state non-finite)'); break
        ro.actions.append(act.copy())
        obs, _, done, info = env.step(act)
        if task == 'grape' and 'gp_contain' in fixes and not info.get('finite', True):
            ro.meta['diverged'] = dict(action=a_i, why='non-finite cloth state after the step')
        ok = bool(info.get('is_success', False))
        ro.succ_boundary.append(ok)
        if ok and first is None:
            first = a_i + 1
        if task == 'needlepick' and (ok or done): break
        if task == 'regrasp' and (done or (first is not None and sum(env._wp_done) >= len(env._waypoints) and a_i + 1 >= first + 3)): break
        if task == 'rings' and (done or (first is not None and a_i + 1 >= first + 2) or env._oracle.phase == 'v3fail'): break
        if task == 'grape':
            if 'diverged' in ro.meta: break
            if env.plan_finished(): extra += 1
            if extra > 3 or done: break
    rec.close()
    ro.snap, ro.env, ro.te = rec.snap, env, te
    ro.success_strict = bool(ro.succ_boundary and ro.succ_boundary[-1] and first is not None)
    if task == 'grape' and 'gp_contain' in fixes:
        _contain_grape(ro, first)
        if getattr(ro, 'diverged', False): ro.success_strict = False
    ro.meta['strict_final_action_rule'] = bool(ro.success_strict)      # the strict flag when it means 'predicate true at the last action of the unmodified episode'
    ro.meta['actions_untrimmed'] = len(ro.actions)
    if task == 'regrasp' and 'rg_stop_first' in fixes and first is not None:
        n = first            # end the episode at the first action boundary where the (5-action hold) predicate holds; the retreat/settle actions after it are not part of the task
        sn = ro.snap
        for k in ('body_q', 'tool', 'grip_state', 'grip_target', 'joints', 'soft'): setattr(sn, k, getattr(sn, k)[:2 * n + 1])
        ro.actions = ro.actions[:n]; ro.succ_boundary = ro.succ_boundary[:n]
        ro.success_strict = bool(ro.succ_boundary[-1])
        ro.meta['stop_at_first_success'] = True
    if isinstance(policy, RegraspTipTrim):
        ro.meta['regrasp_trim'] = policy.log
    ro.meta['first_success_action'] = first
    ro.meta['seconds'] = time.time() - t0
    ro.meta['phase_final'] = getattr(getattr(env, '_oracle', None), 'phase', None) or getattr(env, '_phase_name', None)
    ro.ok = len(ro.snap) == 2 * len(ro.actions) + 1
    return ro


def run_rollout(task, seed, rdraw, scratch=None, fixes=frozenset()):
    scratch = scratch or C.scratch_dir()
    if task in ('peg', 'bipeg', 'pickplace'):
        return run_strict_rigid(task, seed, rdraw, scratch, fixes)
    return run_generic(task, seed, rdraw, fixes)


def to_arrays(ro):
    """Per-frame arrays (world labels) of a finished rollout."""
    T = len(ro.snap); n = C.N_TOOLS[ro.task]
    tool = np.stack(ro.snap.tool).astype(np.float64)
    gs = np.array(ro.snap.grip_state, np.float32); gt = np.array(ro.snap.grip_target, np.float32)
    gt[-1] = gt[-2] if T > 1 else gt[-1]
    A = len(ro.actions); adim = C.ACTION_DIM[ro.task]
    aexec = np.zeros((T, adim), np.float32)
    for a in range(A):
        aexec[2 * a] = ro.actions[a]; aexec[2 * a + 1] = ro.actions[a]
    succ = np.zeros(T, bool)
    for a in range(A):
        succ[2 * a + 2] = ro.succ_boundary[a]
        succ[2 * a + 1] = ro.succ_boundary[a - 1] if a > 0 else False
    succ[0] = False
    first_t = int(np.argmax(succ)) if succ.any() else -1
    return dict(tool_pose_world=tool, gripper_state=gs, gripper_target=gt, action_exec=aexec, success=succ, success_first_t=first_t,
                tool_joints=np.array(ro.snap.joints, np.float32))


# ---------------------------------------------------------------- tracked points (camera fitting / coverage) and reference azimuth
POINT_ATTRS = ('needle_bodies', 'object_bodies', 'block_bodies')
PAD_OBJ, PAD_TOOL = 0.08, 0.04     # sim units (16 mm / 8 mm real): extent of objects / jaws around their reference points


def _axes_pad(p, pad):
    d = np.vstack([np.eye(3), -np.eye(3)]) * pad
    return (p[:, None, :] + d[None]).reshape(-1, 3)


def episode_points(ro):
    """(T, P, 3) sim-unit world points per frame: tool tips, wrists, manipulated objects (+ rings, grape/flap samples), each padded by its physical extent."""
    from vantage.rendering import presentation as look
    te = ro.te; model = te.robot.model
    com = model.body_com.numpy()
    labels = list(model.body_label)
    wrist = [i for i, n in enumerate(labels) if n.split('/')[-1] in ('psm_tool_yaw_link', 'psm2_tool_yaw_link')]
    obj = set()
    for attr in POINT_ATTRS:
        obj |= set(look._flatten(getattr(te, attr, {})))
    if ro.task == 'rings':
        obj |= set(look._flatten(te.source_bodies.get(13, {})))
    obj = sorted(obj)
    T = len(ro.snap); out = []
    ring = None
    if ro.task == 'rings':
        from vantage.tasks.needle_rings_regrasp import RING_IDS
        ring = np.stack([np.asarray(te.ring_geometry(i)[0], float) for i in sorted(RING_IDS)])      # all six rings: the framing must not reveal the target
    for t in range(T):
        q = ro.snap.body_q[t].astype(float)
        pts = [_axes_pad(ro.snap.tool[t][:, :3] / 1000. * S, PAD_TOOL), _axes_pad(q[wrist, :3], PAD_TOOL)]
        if obj:
            qo = q[obj]
            c = qo[:, :3] + Rotation.from_quat(qo[:, 3:]).apply(com[obj])
            pts.append(_axes_pad(c, PAD_OBJ))
        if ring is not None:
            pts.append(_axes_pad(ring, 0.12))
        if ro.task == 'grape':
            g, f = ro.snap.soft[t]
            pts.append(g[::24].astype(float)); pts.append(f[::6].astype(float))
        out.append(np.concatenate(pts))
    P = min(len(o) for o in out)
    return np.stack([o[:P] for o in out]) if len(set(len(o) for o in out)) == 1 else out


def reference_azimuth_deg(ro):
    t = ro.task
    if t == 'needlepick': return 180.
    if t == 'grape': return -25.
    if t == 'rings':
        r = ro.te.robot
        eye = r.link_pose('ecm_end_link')[:3]; tgt = r.link_pose('ecm_tip_link')[:3]
        d = eye - tgt
        return float(np.degrees(np.arctan2(d[1], d[0])))
    return 0.


CHAIN = ['base_link', 'yaw_link', 'pitch_end_link', 'main_insertion_link', 'tool_roll_link', 'tool_pitch_link', 'tool_yaw_link', 'tool_tip_link']


def robot_segment_points(ro, every=6, per_seg=10):
    """Dense points along the PSM kinematic chains (base .. tip) at sampled frames: cameras must keep clear of them."""
    labels = list(ro.te.robot.model.body_label)
    chains = []
    for p in _prefixes(ro.task):
        idx = []
        for n in CHAIN:
            name = p + '_' + n
            m = [i for i, l in enumerate(labels) if l.split('/')[-1] == name]
            if m: idx.append(m[0])
        chains.append(idx)
    out = []
    for t in range(0, len(ro.snap), every):
        q = ro.snap.body_q[t].astype(float)
        for idx in chains:
            P = q[idx, :3]
            for a, b in zip(P[:-1], P[1:]):
                f = np.linspace(0, 1, per_seg)[:, None]
                out.append(a[None] * (1 - f) + b[None] * f)
    return np.concatenate(out)


def robot_chain_frames(ro, every=2, per_seg=10):
    """Per sampled frame the dense chain points of the PSM kinematic chains (list of (n, 3) arrays); the occlusion proxy of the target-ball rule."""
    labels = list(ro.te.robot.model.body_label)
    chains = []
    for p in _prefixes(ro.task):
        idx = []
        for n in CHAIN:
            m = [i for i, l in enumerate(labels) if l.split('/')[-1] == p + '_' + n]
            if m: idx.append(m[0])
        chains.append(idx)
    out = []
    for t in range(0, len(ro.snap), every):
        q = ro.snap.body_q[t].astype(float); pts = []
        for idx in chains:
            P = q[idx, :3]
            for a, b in zip(P[:-1], P[1:]):
                f = np.linspace(0, 1, per_seg)[:, None]
                pts.append(a[None] * (1 - f) + b[None] * f)
        out.append(np.concatenate(pts))
    return out


def needle_track(ro):
    """(T,3) sim-unit needle centre per frame for the needle tasks, else None."""
    from vantage.rendering import presentation as look
    te = ro.te
    if ro.task in ('needlepick', 'regrasp'): ids = sorted(set(look._flatten(te.needle_bodies)))
    elif ro.task == 'rings': ids = sorted(set(look._flatten(te.source_bodies.get(13, {}))))
    else: return None
    com = te.robot.model.body_com.numpy(); out = []
    for q in ro.snap.body_q:
        q = q.astype(float); qo = q[ids]
        out.append((qo[:, :3] + Rotation.from_quat(qo[:, 3:]).apply(com[ids])).mean(0))
    return np.array(out)


def finalize(ro, scene_rules=False):
    if scene_rules:
        from .geometry import SceneGeom
        ro.geom = SceneGeom(ro.te.robot.model, ro.snap.body_q)
        ro.view_targets = np.array([t[:, :3].mean(0) / 1000. * S for t in ro.snap.tool])
        ro.needle_T = needle_track(ro)
    else:
        ro.geom, ro.view_targets, ro.needle_T = None, None, None
    ro.obstacles = robot_segment_points(ro)
    ro.ball = (np.asarray(ro.te.goal, float), robot_chain_frames(ro)) if ro.task == 'rings' else None
    pts = episode_points(ro)
    flat = np.concatenate(pts if isinstance(pts, list) else list(pts))
    ro.points_T = pts
    ro.points_flat = flat
    ro.work_centre = (flat.min(0) + flat.max(0)) / 2
    ro.az0 = reference_azimuth_deg(ro)
    return ro

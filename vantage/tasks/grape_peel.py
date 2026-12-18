"""GrapePeel (task 10): a red grape held by a skewer, ONE pre-cut skin strip peeled off by two PSMs.

MODEL (read before quoting results):
* Grape = Newton VBD tetrahedral soft body (spheroid, cube-to-ball tet mesh). A rigid wooden skewer (static capsule) passes
  through its upper back side; the grape particles around the skewer axis are pinned (inverse mass 0), so the grape cannot roll
  or slide. The grape rests on a platform (the black table).
* Skin strip = VBD cloth patch (the flap) draped over a PRE-CUT strip on the grape surface. THE SIMULATOR CANNOT TEAR SKIN:
  the strip boundary is cut in advance (it is a separate mesh); the rest of the skin is a render-only shell.
  The flap is held on the grape by breakable welds: every flap particle outside the pull tab is snapped back to an anchor that
  follows the grape surface; a weld breaks permanently when an edge to a free neighbour is stretched past STRETCH_BREAK times its
  rest length (stretch-ratio criterion from i4h-physics-simulation stretch_breaking.py, Apache-2.0; evaluated by surgical_sim.softbody.stretch_break, adapted from it).
* Cloth-vs-grape contact uses an invisible static ELLIPSOID proxy shape slightly inside the grape surface (Newton VBD has no
  cloth-vs-tetrahedron contact). The proxy collides with flap particles only (never with the tools in the rigid solver).
* Coupling is one-way (tool poses -> soft bodies), as the other soft-body coupling here. The right tool holds the pull tab with a weld-assisted
  grasp (flap particles pinned to the jaw tip frame while the jaw is closed), the same device the cloth tasks use: the jaws do not
  hold cloth by friction. The left tool is a finite-aperture press/steadying contact (see oracle), not a straddling clamp.
Success is computed from particle state only (see GrapePeel.evaluate).
"""
import numpy as np
import warp as wp
from surgical_sim.warp_cache import warp_cache_dir
wp.config.kernel_cache_dir = warp_cache_dir()
import newton
from scipy.spatial.transform import Rotation
from surgical_sim.robots.psm_pair import PsmPair
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.softbody.stretch_break import measure_and_break
from vantage.rendering.presentation import boundary_faces

class _EdgeStretch:
    """Edge length / rest length and the over-threshold mask, from the stretch-break kernel (surgical_sim.softbody.stretch_break) with one
    edge per element. It runs on the CPU device because the flap positions are already host arrays; on that device its ratios are
    bit-identical to the NumPy expression it replaces (the CUDA device differs in the last bit through fused multiply-add)."""

    def __init__(self, edges, rest, threshold):
        n = len(edges)
        self.rest_ref, self.threshold = rest, float(threshold)
        self.edges = wp.array(np.asarray(edges, np.int32), dtype=wp.vec2i, device='cpu')
        self.element_edges = wp.array(np.arange(n, dtype=np.int32)[:, None], dtype=wp.int32, device='cpu')
        self.rest = wp.array(np.asarray(rest, np.float32), dtype=wp.float32, device='cpu')
        self.active = wp.empty(n, dtype=wp.int32, device='cpu')

    def __call__(self, flap_positions):
        positions = wp.array(np.ascontiguousarray(flap_positions, np.float32), dtype=wp.vec3, device='cpu')
        self.active.fill_(1)
        ratio, _ = measure_and_break(positions, self.edges, self.element_edges, self.rest, self.active, self.threshold)
        return ratio.numpy(), self.active.numpy() == 0


S = 5.0
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def ellipsoid_tets(n, a, c):
    """Cube-to-ball mapped Kuhn tet mesh of a spheroid (semi axes a, a, c). Returns (vertices (V,3), tets (T,4))."""
    g = np.linspace(-1., 1., n + 1)
    P = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    n2 = np.linalg.norm(P, axis=1); ninf = np.abs(P).max(1)
    P = P * np.where(n2 > 1e-12, ninf / np.maximum(n2, 1e-12), 1.)[:, None]
    P = P * np.array([a, a, c])
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    import itertools
    tets = []
    for i, j, k in itertools.product(range(n), repeat=3):
        for perm in itertools.permutations(range(3)):
            v = np.array([i, j, k]); path = [v.copy()]
            for ax in perm:
                v = v.copy(); v[ax] += 1; path.append(v)
            tets.append([idx(*p) for p in path])
    tets = np.array(tets)
    p = P[tets]
    vol = np.einsum('ij,ij->i', np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    flip = vol < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    keep = np.abs(vol) > 1e-14
    return P, tets[keep]


def project_out_of_boxes(X, boxes, r, skip=None):
    """Frictionless position projection: points of X (N,3) closer than r to (or inside) any oriented box (centre, R (3x3 local->world), half) are moved out along
    the box's outward normal (closest-point direction outside, nearest-face axis inside). Returns the number of points moved. Used for the jaw/grape contact
    (physics, with r = JAW_CONTACT) and for the render skin vertices (r = 0.4 mm), so both agree on where the jaw sits in the grape."""
    moved = 0
    for c, R, h in boxes:
        q = (X - c) @ R
        d = np.abs(q) - h
        cand = np.flatnonzero((d < r).all(1))
        if skip is not None and len(cand):
            cand = cand[~skip[cand]]
        if not len(cand):
            continue
        qq = q[cand]; dd = d[cand]
        inside = (dd < 0).all(1)
        cp = np.clip(qq, -h, h); vec = qq - cp; dist = np.linalg.norm(vec, axis=1)
        nloc = np.zeros_like(qq); push = np.zeros(len(cand))
        o = ~inside
        nloc[o] = vec[o] / np.maximum(dist[o], 1e-9)[:, None]; push[o] = np.maximum(r - dist[o], 0.)
        if inside.any():
            idx = np.flatnonzero(inside)
            ax = np.argmax(dd[idx], axis=1)
            sg = np.sign(qq[idx, ax]); sg[sg == 0] = 1.
            nloc[idx, ax] = sg; push[idx] = r - dd[idx, ax]
        X[cand] += (nloc * push[:, None]) @ R.T
        moved += int((push > 0).sum())
    return moved


def strip_ok(lifted_area_frac, tool_holds_strip, grape_disp, intact, area_frac, disp_max):
    """One action of the GrapePeel predicate (pure): enough of the strip detached and lifted, the tool holds it, the grape stays put, nothing flew off."""
    return bool(lifted_area_frac >= area_frac and tool_holds_strip and grape_disp <= disp_max and intact)


def latch(hold, ok, latched, hold_actions):
    """Consecutive-action hold counter with a success latch: once `hold_actions` successes in a row were seen, success stays true."""
    hold = hold + 1 if ok else 0
    return hold, bool(latched or hold >= hold_actions)


class _PairSoftEnv:
    """Self-contained two-PSM + VBD soft-body coupling (copied from the cloth-task coupling so that this task stands alone)."""
    SCALING = S
    TICKS_PER_ACTION = 48
    SUBSTEP_VBD = 4
    CLOTH_DEVICE = 'cuda:0'
    MODE = 'yaw'
    ATTACH_RADIUS = 0.0055
    WORKSPACE = [[[.50, .60], [-.01, .06], [.675, .745]], [[.50, .60], [-.06, .01], [.675, .745]]]
    TIP_TO_EEF = 0.051
    frame_hook = None
    FRAME_EVERY = 12

    def __init__(self, seed=None, **kw):
        from gymnasium import spaces
        for k, v in kw.items():
            setattr(self, k, v)
        self.rng = np.random.RandomState(seed)
        self.action_space = spaces.Box(-1., 1., shape=(10,), dtype=np.float32)
        self.reset()

    def _make_pair(self):
        return PsmPair(scale=S, mode=self.MODE, scene_builder=self._scene, workspace_limits=self.WORKSPACE,
                       controller_factory=lambda robot: CoupledContactMotor(robot))

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.pair = self._make_pair()
        self.robot = self.pair.robot
        self.workspace1, self.workspace2 = self.pair.workspace
        if self.READY_POSE is not None:
            self.pair.reset_positions(np.asarray(self.READY_POSE, float))
        self.attach = [None, None]
        self._init_cloth()
        self.elapsed_steps = 0
        return self._get_obs()

    @staticmethod
    def _lerp_pose(a, b, f):
        out = a + (b - a) * f
        sign = np.where((a[:, 3:] * b[:, 3:]).sum(1, keepdims=True) < 0, -1.0, 1.0)
        out[:, 3:] = a[:, 3:] + (b[:, 3:] * sign - a[:, 3:]) * f
        out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
        return out

    def _pinned_positions(self, qk):
        out = {}
        for arm, att in enumerate(self.attach):
            if att is None:
                continue
            pose = qk[att['body']]
            R = Rotation.from_quat(pose[3:])
            out.update(zip(att['ids'], R.apply(att['offsets']) + pose[:3]))
        return out

    def _pinned_mask(self):
        mask = np.zeros(self.cmodel.particle_count, bool)
        for att in self.attach:
            if att is not None:
                mask[att['ids']] = True
        return mask

    def grasp_attach(self, arm, radius=None, ids=None):
        """Pin the given cloth particles to the jaw-tip frame until the jaw opens (weld-assisted grasp)."""
        if self.attach[arm] is not None:
            return
        prefix = self.pair.prefixes[arm]
        body = self.robot.bodies[prefix + '_tool_tip_link']
        pose = self.robot.state.body_q.numpy()[body]
        pos = self.cloth_pos_full()
        taken = self._pinned_mask()
        ids = [i for i in ids if not taken[i]]
        if not ids:
            return
        R = Rotation.from_quat(pose[3:])
        self.attach[arm] = dict(ids=np.array(ids), offsets=R.inv().apply(pos[ids] - pose[:3]), body=body)
        self._set_inv_mass()

    def grasp_release(self, arm):
        if self.attach[arm] is None:
            return
        self.attach[arm] = None
        self._set_inv_mass()

    def cloth_pos_full(self):
        return self.cs0.particle_q.numpy()

    def step(self, action):
        action = np.asarray(action, float)
        if action.shape != (10,) or not np.isfinite(action).all():
            raise ValueError('Expected a finite ten-value action')
        action = np.clip(action, -1, 1)
        for arm in range(2):
            if action[arm * 5 + 4] >= 0:
                self.grasp_release(arm)
        self.pair.apply_action(action)
        dt = 1 / 240
        for t in range(self.TICKS_PER_ACTION):
            self.robot.step(dt, substeps=1)
            self._cloth_tick(dt, self.robot.state.body_q.numpy(), self.robot.state.body_qd.numpy())
            if self.frame_hook is not None and t % self.FRAME_EVERY == self.FRAME_EVERY - 1:
                self.frame_hook()
        self.elapsed_steps += 1
        flags = self.evaluate()
        info = {'is_success': flags['success'], 'flags': flags, 'finite': bool(np.isfinite(self.cloth_pos()).all())}
        return self._get_obs(), 0., self.elapsed_steps >= self.max_episode_steps, info


class _OracleBase:
    TIP_TO_EEF = 0.051

    def __init__(self, env):
        self.env = env
        self.events = []

    def tip(self, arm):
        return self.env.robot.link_pose(self.env.pair.prefixes[arm] + '_tool_tip_link')[:3]

    def patch(self, arm):
        att = self.env.attach[arm]
        return self.env.cloth_pos_full()[att['ids']].mean(0)


class GrapePeel(_PairSoftEnv):
    max_episode_steps = 170
    PLATFORM_TOP = 3.39
    SLEEP = False
    VEL_DAMP = None
    GRASP = 'attach'
    # --- geometry (scene units; scene = 5 x real) ---
    # Sizes follow a reference clip; the grape is ~2.1-2.8 jaw lengths wide,
    # so against the fixed PSM jaw (pad 51 mm, jaw visual 63.5 mm, shaft 57 mm, finite-aperture gap ~11 mm) it is 140 mm x 182 mm.
    GRAPE = dict(a=0.070, c=0.091, n=10, radius=0.004, density=1.0, k_mu=600., k_lambda=600., k_damp=1e-3)
    PROXY_INSET = 0.0015           # proxy ellipsoid sits this far inside the grape surface; flap particle centres rest on the surface
    YAW_JITTER = 0.35              # rad: seeded grape yaw about the vertical (strip azimuth and skewer heading rotate with it)
    SKEWER = dict(psi=0.60, phi=np.deg2rad(-150.), radius=0.0105, length=0.20, depth=0.05, pin_radius=0.024)
    STRIP = dict(psi1=0.35, psi2=1.15, width=0.043, rows=15, cols=10, tab_rows=3, phi=np.deg2rad(25.), wander=0.0025)
    FLAP = dict(density=1.0, tri_ke=200., tri_ka=200., tri_kd=1e-3, edge_ke=1e-6, edge_kd=1e-4, radius=0.0015)
    VEL_DAMP = dict(clear=0.97, hold=0.80, release=0.93)   # velocity factor per 1/240 s tick on free (not welded, not pinned) flap particles by oracle phase (default 1.0 = none, so the tear and the peel are not slowed); None = off
    # Self contact must stay OFF: with it on, the soft grape's own surface edges/particles repel each other and the body runs away
    # (measured: max particle displacement 11 -> 46 mm in 240 ticks with it on, 11 mm then flat with it off). Cost: the flap has no
    # flap-vs-flap contact (the oracle never folds it over itself).
    VBD = dict(iterations=8, particle_enable_self_contact=False)
    SOFT_CONTACT = dict(ke=1e4, kd=1e-2, mu=1.5, margin=0.004, shape_mu=1.5, shape_ke=1e4, shape_kd=1e-3)
    STRETCH_BREAK = 1.25           # weld breaks when an edge to a free neighbour exceeds this multiple of its rest length
    # --- scripted seam release (the tear stage). NOT a fracture simulation. Causal rule (GrapePeel._tear_update): the tip must be INSIDE the skin
    # (within TEAR_TOUCH above or any depth below the grape surface under it) and within TEAR_DIST (horizontal) of the seam; the tip's arc position on the
    # seam path is tracked monotonically; a bond is released only when its arc position plus its own lag (0-3 mm) is at least TEAR_LAG behind the tip.
    # So the front is always >= TEAR_LAG behind the tip and can never move faster than the tip along the path.
    TEAR_DIST = 0.006
    TEAR_TOUCH = 0.004             # tip counts as touching/inserted when it is at most this far ABOVE the surface (it is meant to be below)
    TEAR_ADV = 0.014               # the tip arc position is searched only within [front window - 12 mm, + 14 mm] of the current one (no jumping to the other edge)
    TEAR_LAG = 0.003               # nominal distance the front stays behind the tip along the seam
    TEAR_FRAC = 0.90               # seam fraction that must be broken before the tab grasp
    ANCHOR_MAX = 0.002             # soft clamp of the grape-surface displacement the welded strip follows (scene)
    JAW_CONTACT = 0.003            # grape particles are held this far (scene) outside the jaw pad boxes by the projection (particle radius 4 mm)
    JAW_MU = 0.02                  # jaw shape friction (effective jaw-grape friction sqrt(1.5 * 0.02) = 0.17)
    SKIN_T = 0.00075               # skin thickness (scene): 0.15 mm real x 5 (real grape skin ~0.1-0.2 mm)
    TEAR_DEPTH = 0.0015            # tip depth below the grape surface along the seam: skin + 0.75 mm of flesh (scene)
    GRASP_DEPTH = 0.0010           # tip depth below the surface at the tab grasp
    INSERT_TIP_MAX = 0.006         # envelope: tip depth <= 6 mm (4 % of the 140 mm grape thickness)
    INSERT_JAW_MAX = 0.012         # envelope: any jaw pad corner depth <= 12 mm (8.6 %)
    GAP_BASE = 0.0045              # render only: mean seam opening width, varies along the seam (seeded smooth noise 0.55-1.45 x)
    CURL_BASE = 0.0020             # render only: skin edge lift
    # --- task predicate ---
    H_LIFT = 0.010                 # strip area counts as lifted when its centre is this far above the grape surface (scene; 2 mm real)
    AREA_FRAC = 0.70               # fraction of the strip area that must be detached AND lifted
    HOLD_ACTIONS = 3
    GRAPE_DISP_MAX = 0.004         # centroid displacement of the grape from its settled rest (scene; 0.8 mm real)
    TOL_MM = 0.5                   # scene mm, same tolerance as penetration_meter.TOL_MM
    # --- tool jaw: finite aperture ramp, as SoftBlockRetract.APERTURE / JAW_RATE ---
    APERTURE = 0.22
    JAW_RATE = 0.08
    READY_POSE = ((2.74, .13, 3.66), (2.74, -.13, 3.66))
    SETTLE_TICKS = 480
    MEASURE = False
    USE_PROXY = True
    REST_LOCK_SPEED = 0.03   # mm per tick (7 mm/s): after release, once every loose strip particle moves slower than this for REST_LOCK_TICKS, the strip is frozen (rest lock / sleep)
    REST_LOCK_TICKS = 48
    ORACLE_HOLD_N = 8        # actions the strip is held after the carry (1.6 s)
    ORACLE_RELEASE = False   # append a release phase (open the right jaw, 3 s rest) so flap stability at rest can be measured
    run_full_plan = True

    # ------------------------------------------------------------------ scene
    def _grape_frame(self):
        g = self.GRAPE
        tilt = Rotation.from_rotvec(np.r_[self.rng.uniform(-1, 1, 2), 0.] * np.deg2rad(3.))
        yaw = Rotation.from_euler('z', self.rng.uniform(-self.YAW_JITTER, self.YAW_JITTER))   # grape (and strip, skewer) heading
        self.gR = (yaw * tilt).as_matrix()
        ax = np.array([g['a'], g['a'], g['c']])
        h = float(np.linalg.norm(self.gR[2] * ax))        # lowest point of the rotated spheroid below its centre
        self.gC = np.array([2.75 + self.rng.uniform(-.01, .01), self.rng.uniform(-.008, .008), self.PLATFORM_TOP + h - 0.0004])

    def _ell_point(self, psi, phi, a=None, c=None):
        g = self.GRAPE; a = g['a'] if a is None else a; c = g['c'] if c is None else c
        return np.array([a * np.sin(psi) * np.cos(phi), a * np.sin(psi) * np.sin(phi), c * np.cos(psi)])

    def _scene(self, b):
        g = self.GRAPE
        b.add_shape_box(-1, wp.transform((2.75, 0.0, self.PLATFORM_TOP - 0.5), wp.quat_identity()), hx=0.45, hy=0.45, hz=0.5)
        self._grape_frame()
        R, C = self.gR, self.gC
        # ---- grape tets
        V, tets = ellipsoid_tets(g['n'], g['a'], g['c'])
        world = V @ R.T + C
        self.grape_start = b.particle_count
        self.particle_start = 0
        b.add_soft_mesh(pos=wp.vec3(0., 0., 0.), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0., 0., 0.),
                        vertices=[wp.vec3(*v) for v in world], indices=tets.reshape(-1).tolist(), density=g['density'],
                        k_mu=g['k_mu'], k_lambda=g['k_lambda'], k_damp=g['k_damp'], particle_radius=g['radius'])
        self.n_grape = b.particle_count - self.grape_start
        self.grape_tets = tets
        self.grape_faces = boundary_faces(tets)
        self.grape_surface_ids = np.unique(self.grape_faces)
        # ---- skewer (rigid, static): enters the upper back side, pins the grape particles near its inner segment
        s = self.SKEWER
        psi = s['psi'] + self.rng.uniform(-.08, .08); phi = s['phi'] + self.rng.uniform(-.14, .14)
        entry_l = self._ell_point(psi, phi) * 0.985
        inward_l = -entry_l / np.linalg.norm(entry_l) * np.array([1., 1., .8]) + self.rng.uniform(-.1, .1, 3) * np.array([1, 1, .5])
        inward_l /= np.linalg.norm(inward_l)
        self.skewer_entry = C + R @ entry_l
        self.skewer_dir_in = R @ inward_l          # unit vector, entry -> into the grape
        inner = self.skewer_entry + self.skewer_dir_in * s['depth']
        outer = self.skewer_entry - self.skewer_dir_in * s['length']
        mid = (inner + outer) / 2; half = np.linalg.norm(outer - inner) / 2
        axis = (inner - outer) / np.linalg.norm(inner - outer)
        q = Rotation.align_vectors([axis], [[0, 0, 1.]])[0].as_quat() if abs(axis[2]) < 0.9999 else np.array([0, 0, 0, 1.])
        cfg = newton.ModelBuilder.ShapeConfig(has_particle_collision=False, has_shape_collision=True)
        b.add_shape_capsule(-1, wp.transform(tuple(mid), tuple(q)), radius=s['radius'], half_height=float(half - s['radius']), cfg=cfg)
        self.skewer_inner, self.skewer_outer = inner, outer
        seg = inner - self.skewer_entry
        gp = world
        t = np.clip(((gp - self.skewer_entry) @ seg) / (seg @ seg), 0, 1)
        dist = np.linalg.norm(gp - (self.skewer_entry + t[:, None] * seg), axis=1)
        self.pinned_grape = np.flatnonzero(dist < s['pin_radius']) + self.grape_start
        for i in self.pinned_grape:
            b.particle_mass[i] = 0.0
        self._grape_pinned = np.zeros(self.n_grape, bool); self._grape_pinned[self.pinned_grape - self.grape_start] = True
        # ---- invisible static ellipsoid proxy for the cloth (particles only)
        inset = self.PROXY_INSET
        pcfg = newton.ModelBuilder.ShapeConfig(has_particle_collision=True, has_shape_collision=False, is_visible=False)
        qg = Rotation.from_matrix(R).as_quat()
        if self.USE_PROXY:
            self.proxy_shape = b.shape_count
            b.add_shape_ellipsoid(-1, wp.transform(tuple(C), tuple(qg)), rx=g['a'] - inset, ry=g['a'] - inset, rz=g['c'] - inset, cfg=pcfg)
        # ---- flap cloth on a pre-cut strip, draped on the grape surface (rest state = draped, stress free)
        st = self.STRIP
        phi0 = st['phi'] + self.rng.uniform(-.14, .14)
        rows, cols = st['rows'], st['cols']
        # uniform arc length along the meridian
        psis = np.linspace(st['psi1'], st['psi2'], 400)
        pts = np.array([self._ell_point(p, phi0) for p in psis])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        self.strip_len = float(arc[-1])
        s_rows = np.linspace(0, arc[-1], rows)
        ps = np.interp(s_rows, arc, psis)
        sup = np.array([g['a'] - inset + self.FLAP['radius'], g['a'] - inset + self.FLAP['radius'], g['c'] - inset + self.FLAP['radius']])
        P = np.zeros((rows, cols, 3))
        # irregular outline (seeded): an oval whose width tapers to ~45 % at both ends, a wandering centre line (a few mm), and independent
        # left/right edge wobble, so the seam is a smooth closed curve with rounded ends instead of a rectangle
        sh = np.random.RandomState(int(self.rng.randint(1 << 30)))
        ph = sh.uniform(0, 2 * np.pi, 6); amp = st['wander'] * sh.uniform(.7, 1.3, 2)
        self.strip_shape = dict(phases=ph.tolist(), wander_amp=amp.tolist())
        for i, p in enumerate(ps):
            u = s_rows[i] / arc[-1]
            base = self._ell_point(p, phi0)
            lat = np.array([-np.sin(phi0), np.cos(phi0), 0.])
            wander = amp[0] * np.sin(2 * np.pi * 1.1 * u + ph[0]) + amp[1] * np.sin(2 * np.pi * 2.3 * u + ph[1])
            prof = 0.28 + 0.72 * (1. - abs(2. * u - 1.) ** 2.6) ** (1. / 2.6)      # superellipse ends: rounded corners, 28 % width at the end rows
            if not st.get('irregular', True):          # the v2 rectangle (kept only to measure the before/after seam shape)
                wander = 0.; prof = 1.
            hl = 0.5 * st['width'] * prof * (1 + 0.07 * np.sin(2 * np.pi * 1.7 * u + ph[2]) + 0.03 * np.sin(2 * np.pi * 3.3 * u + ph[3]))
            hr = 0.5 * st['width'] * prof * (1 + 0.07 * np.sin(2 * np.pi * 1.4 * u + ph[4]) + 0.03 * np.sin(2 * np.pi * 3.7 * u + ph[5]))
            if not st.get('irregular', True):
                hl = hr = 0.5 * st['width']
            for j in range(cols):
                t = 2. * j / (cols - 1) - 1.
                w = wander + (t * hr if t >= 0 else t * hl)
                x = base + lat * w
                x = x / np.sqrt(((x / sup) ** 2).sum())
                P[i, j] = x
        self.strip_phi = phi0
        self.strip_s = s_rows
        Pw = (P.reshape(-1, 3) @ R.T + C)
        tri = []
        for i in range(rows - 1):
            for j in range(cols - 1):
                a_, b_, c_, d_ = i * cols + j, i * cols + j + 1, (i + 1) * cols + j, (i + 1) * cols + j + 1
                tri += [(a_, c_, b_), (b_, c_, d_)]
        tri = np.array(tri)
        nrm = np.cross(Pw[tri[:, 1]] - Pw[tri[:, 0]], Pw[tri[:, 2]] - Pw[tri[:, 0]])
        outward = Pw[tri].mean(1) - C
        if (np.einsum('ij,ij->i', nrm, outward) < 0).mean() > .5:
            tri = tri[:, [0, 2, 1]]
        f = self.FLAP
        self.flap_start = b.particle_count
        b.add_cloth_mesh(pos=wp.vec3(0., 0., 0.), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0., 0., 0.),
                         vertices=[wp.vec3(*v) for v in Pw], indices=tri.reshape(-1).tolist(), density=f['density'],
                         tri_ke=f['tri_ke'], tri_ka=f['tri_ka'], tri_kd=f['tri_kd'], edge_ke=f['edge_ke'], edge_kd=f['edge_kd'],
                         particle_radius=f['radius'])
        self.n_flap = b.particle_count - self.flap_start
        self.flap_tris = tri
        self.flap_rows, self.flap_cols = rows, cols
        self.particle_count = b.particle_count
        b.color()

    def _make_pair(self):
        pair = super()._make_pair()
        orig = pair._action_target

        def target(pose, action, arm, block_gripper):
            p, r, jaw = orig(pose, action, arm, block_gripper)
            if self.APERTURE is None:
                return p, r, jaw
            cur = self._jaw_cmd[arm]
            want = jaw if jaw > 0 else self.APERTURE
            if self.JAW_RATE is not None:
                want = float(np.clip(want, cur - self.JAW_RATE, cur + 1.0))
            self._jaw_cmd[arm] = want
            return p, r, want
        pair._action_target = target
        return pair

    # ------------------------------------------------------------ cloth/soft coupling
    def _init_cloth(self):
        self._jaw_cmd = [np.deg2rad(40.), np.deg2rad(40.)]
        bd = self.robot.builder
        if self.USE_PROXY:
            # The proxy ellipsoid must act on flap particles only: grape particles are all INSIDE it. Newton skips particle-shape
            # contacts between different non-global worlds, so grape particles go to world 0, flap particles and proxy to world 1;
            # the platform and the tools stay global (-1) and touch everything. (Only this second finalisation is edited; the
            # robot's own model was already built.)
            for i in range(self.grape_start, self.grape_start + self.n_grape):
                bd.particle_world[i] = 0
            for i in range(self.flap_start, self.flap_start + self.n_flap):
                bd.particle_world[i] = 1
            bd.shape_world[self.proxy_shape] = 1
            bd.world_count = 2
        m = bd.finalize(device=self.CLOTH_DEVICE)
        self.cmodel = m
        sc = self.SOFT_CONTACT
        m.soft_contact_ke = sc['ke']; m.soft_contact_kd = sc['kd']; m.soft_contact_mu = sc['mu']
        for name, val in (('shape_material_mu', sc['shape_mu']), ('shape_material_ke', sc['shape_ke']),
                          ('shape_material_kd', sc['shape_kd'])):
            arr = getattr(m, name)
            arr.assign(np.full(arr.shape, val, dtype=np.float32))
        # Contact friction is sqrt(soft_contact_mu * shape_mu): a low-friction jaw slides through the grape surface instead of ploughing (dragging) the surface
        # particles along the path (measured: with jaw mu 1.5 the grape's max particle displacement reached 60 mm during the tear and the strip went NaN)
        jn = self.robot.model.body_label; sbd = m.shape_body.numpy()
        jaw_sh = [i for i in range(m.shape_count) if sbd[i] >= 0 and jn[sbd[i]].split('/')[-1].split('_tool_')[-1] in ('gripper1_link', 'gripper2_link')]
        mu_arr = m.shape_material_mu.numpy(); mu_arr[jaw_sh] = self.JAW_MU; m.shape_material_mu.assign(mu_arr)
        # Jaw/grape contact is done by frictionless position projection (project_out_of_boxes, JAW_CONTACT) instead of VBD penalty contact: with VBD contact the pad
        # ploughed the grape surface along the seam (60 mm particle displacement) and pushed the welded strip particles that the weld snap puts back (NaN).
        # So the jaw boxes lose their COLLIDE_PARTICLES flag here; the platform, proxy and (for the left jaw) nothing else is changed.
        fl = m.shape_flags.numpy(); fl[jaw_sh] &= ~4; m.shape_flags.assign(fl)
        ty = m.shape_type.numpy(); sxx = m.shape_transform.numpy(); hh = m.shape_scale.numpy()
        self.jaw_box_shapes = [i for i in jaw_sh if ty[i] == 7]
        self._jb = [(int(sbd[i]), sxx[i].copy(), hh[i].copy()) for i in self.jaw_box_shapes]
        self._jb_arm = [0 if jn[b].split('/')[-1].startswith('psm_') else 1 for b, _, _ in self._jb]
        self.cs0 = m.state(); self.cs1 = m.state(); self.ccontrol = m.control()
        q = self.robot.state.body_q.numpy(); qd = self.robot.state.body_qd.numpy()
        self._prev_q = q.copy()
        for st in (self.cs0, self.cs1):
            st.body_q.assign(q); st.body_qd.assign(qd)
        self.pipeline = newton.CollisionPipeline(m, soft_contact_margin=sc['margin'])
        self.contacts = self.pipeline.contacts()
        self.vbd = SolverVBD(m, integrate_with_external_rigid_solver=True, **self.VBD)
        self._inv_mass0 = m.particle_inv_mass.numpy().copy()
        self._mass0 = m.particle_mass.numpy().copy()
        self.flap_ids = np.arange(self.flap_start, self.flap_start + self.n_flap)
        rows, cols = self.flap_rows, self.flap_cols
        self.flap_row = np.repeat(np.arange(rows), cols)
        # seam = perimeter of the strip except the tab end (row 0): left edge down, far end across, right edge up (path order)
        col = np.tile(np.arange(cols), rows)
        order = [i * cols for i in range(rows)] + [(rows - 1) * cols + j for j in range(1, cols)] + [i * cols + cols - 1 for i in range(rows - 2, -1, -1)]
        self.seam_order = np.array(order)
        self.is_seam = np.zeros(self.n_flap, bool); self.is_seam[self.seam_order] = True
        self.seam_on = self.is_seam.copy()                    # intact skin: every seam bond holds
        self.weld_on = (self.flap_row >= self.STRIP['tab_rows']) | self.is_seam
        self.seam_break_tick = np.full(self.n_flap, -1)
        self.tear_progress = 0.0; self._tick = 0; self.tear_started_tick = None
        self.flap_log = []; self.log_phase = ('clear', 'hold')
        self._locked = np.zeros(self.n_flap, bool); self._calm = 0; self._pf = None; self.rest_lock_tick = None
        # cloth edges (for the stretch criterion) and rest lengths
        ed = set()
        for t in self.flap_tris:
            for a_, b_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                ed.add((min(a_, b_), max(a_, b_)))
        self.flap_edges = np.array(sorted(ed))
        q0 = self.cs0.particle_q.numpy()
        self.flap_edge_rest = np.linalg.norm(q0[self.flap_ids][self.flap_edges[:, 0]] - q0[self.flap_ids][self.flap_edges[:, 1]], axis=1)
        self.flap_rest = q0[self.flap_ids].copy()
        pr = self.flap_rest[self.seam_order]
        self.seam_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]      # arc coordinate along the seam path
        self.seam_total = float(self.seam_s[-1])
        rs = np.random.RandomState(7 + int(self.rng.randint(1 << 30)))
        npath = len(self.seam_order)
        self.seam_lag = rs.uniform(0., 0.003, npath)                    # per-bond extra lag: the torn edge is ragged, bonds never release ahead of the front
        phs = rs.uniform(0, 2 * np.pi, 6)
        nz = lambda f0, f1, f2, o: 0.5 + 0.5 * (0.5 * np.sin(2 * np.pi * self.seam_s / f0 + phs[o]) + 0.3 * np.sin(2 * np.pi * self.seam_s / f1 + phs[o + 1]) + 0.2 * np.sin(2 * np.pi * self.seam_s / f2 + phs[o + 2]))
        self.seam_gap = np.zeros(self.n_flap); self.seam_gap[self.seam_order] = self.GAP_BASE * (0.55 + 0.9 * nz(0.080, 0.045, 0.028, 0))
        self.seam_curl = np.zeros(self.n_flap); self.seam_curl[self.seam_order] = self.CURL_BASE * (0.6 + 0.8 * nz(0.070, 0.040, 0.025, 3))
        self.seam_path_s = np.zeros(self.n_flap); self.seam_path_s[self.seam_order] = self.seam_s
        self.tear_log = []; self.tip_xyz = [np.zeros(3), np.zeros(3)]
        # inward direction of each seam particle (toward the strip centre line / previous row), render only
        P3 = self.flap_rest.reshape(rows, cols, 3)
        inward = np.zeros((rows, cols, 3))
        cen = P3.mean(1)
        for i in range(rows):
            inward[i, 0] = P3[i, 1] - P3[i, 0]; inward[i, -1] = P3[i, -2] - P3[i, -1]
        for j in range(cols):
            inward[-1, j] = inward[-1, j] + (P3[-2, j] - P3[-1, j])
        inward = inward.reshape(-1, 3); nz = np.linalg.norm(inward, axis=1, keepdims=True)
        self.seam_inward = np.where(nz > 1e-9, inward / np.maximum(nz, 1e-9), 0.) * self.is_seam[:, None]
        # weld anchors follow the grape surface: inverse-distance interpolation of the 3 nearest surface particles
        sid = self.grape_surface_ids + self.grape_start
        self._w_ids = sid
        d = np.linalg.norm(self.flap_rest[:, None] - q0[sid][None], axis=2)
        nn = np.argsort(d, axis=1)[:, :3]
        w = 1. / np.maximum(np.take_along_axis(d, nn, 1), 1e-5); w /= w.sum(1, keepdims=True)
        self._w_nn, self._w_w = nn, w
        self._w_rest = q0[sid].copy()
        self.welds_enabled = True
        self.attach = [None, None]
        self.stat = dict(max_stretch=0., breaks=0)
        self.flap_area_w = self.flap_area_weights()
        for _ in range(self.SETTLE_TICKS):
            self._cloth_tick(1 / 240)
        qs = self.cs0.particle_q.numpy()
        self.grape_rest = qs[self.grape_start:self.grape_start + self.n_grape].copy()
        self.grape_c0 = self.grape_rest.mean(0)
        self.flap_settled = qs[self.flap_ids].copy()
        self.stat = dict(max_stretch=0., breaks=0)
        self.weld_on = (self.flap_row >= self.STRIP['tab_rows']) | self.is_seam
        self.seam_on = self.is_seam.copy(); self.seam_break_tick[:] = -1
        self.tear_progress = 0.0; self._tick = 0; self.tear_started_tick = None
        self.flap_log = []; self.log_phase = ('clear', 'hold')
        self._locked = np.zeros(self.n_flap, bool); self._calm = 0; self._pf = None; self.rest_lock_tick = None
        self.goal = np.zeros(3)
        self.success_latched = False; self._hold = 0

    def flap_area_weights(self):
        p = self.flap_rest_tri_pos()
        a = 0.5 * np.linalg.norm(np.cross(p[self.flap_tris[:, 1]] - p[self.flap_tris[:, 0]],
                                          p[self.flap_tris[:, 2]] - p[self.flap_tris[:, 0]]), axis=1)
        w = np.zeros(self.n_flap)
        for k in range(3):
            np.add.at(w, self.flap_tris[:, k], a / 3)
        return w

    def flap_rest_tri_pos(self):
        return self.cs0.particle_q.numpy()[self.flap_ids]

    def _anchors(self, q, clamp=True):
        """Weld anchors: the strip follows the grape surface displacement (IDW of the 3 nearest surface particles). The displacement is soft-clamped to about
        ANCHOR_MAX per surface particle so a deep jaw dent (up to 13 mm) cannot drag the welded strip into 10-20x edge stretches (that went NaN near the tab end)."""
        disp = q[self._w_ids] - self._w_rest
        if clamp:
            mag = np.linalg.norm(disp, axis=1, keepdims=True)
            disp = disp / np.sqrt(1. + (mag / self.ANCHOR_MAX) ** 2)
        return self.flap_rest + np.einsum('ik,ikj->ij', self._w_w, disp[self._w_nn])

    def _cloth_tick(self, dt, new_q=None, new_qd=None):
        n = self.SUBSTEP_VBD
        if new_q is None:
            new_q = self._prev_q; new_qd = np.zeros_like(self.robot.state.body_qd.numpy())
        prev = self._prev_q
        pinned_any = any(a is not None for a in self.attach)
        for k in range(1, n + 1):
            qk = self._lerp_pose(prev, new_q, k / n)
            pins = self._pinned_positions(qk) if pinned_any else None
            self.cs0.clear_forces(); self.cs1.clear_forces()
            self.cs1.body_q.assign(qk); self.cs1.body_qd.assign(new_qd)
            if self.welds_enabled or pins:
                pq = self.cs0.particle_q.numpy(); pqd = self.cs0.particle_qd.numpy()
                if self.welds_enabled:
                    on = self.weld_on & ~self._pinned_mask()[self.flap_ids]
                    pq[self.flap_ids[on]] = self._anchors(pq)[on]; pqd[self.flap_ids[on]] = 0.
                if pins:
                    for i, p in pins.items():
                        pq[i] = p
                    pqd = np.where(self._pinned_mask()[:, None], 0., pqd)
                if self.VEL_DAMP:
                    loose = (~self.weld_on) & ~self._pinned_mask()[self.flap_ids]
                    fac = self.VEL_DAMP.get(self._phase_name, 1.0) ** (1. / n)
                    pqd[self.flap_ids[loose]] *= fac
                self.cs0.particle_q.assign(pq); self.cs0.particle_qd.assign(pqd)
            self.vbd.rebuild_bvh(self.cs0)
            self.pipeline.collide(self.cs1, self.contacts)
            self.vbd.step(self.cs0, self.cs1, self.ccontrol, self.contacts, dt / n)
            if self.welds_enabled or pins:
                pq = self.cs1.particle_q.numpy(); pqd = self.cs1.particle_qd.numpy(); dirty = False
                g0 = self.grape_start; gs = slice(g0, g0 + self.n_grape)
                Xg = pq[gs].copy()
                if project_out_of_boxes(Xg, self.jaw_boxes_world(qk), self.JAW_CONTACT, skip=self._grape_pinned):
                    pq[gs] = Xg; dirty = True
                if self.welds_enabled:
                    self._weld_update(pq, pqd)
                    dirty = True
                if pins:
                    for i, p in pins.items():
                        pq[i] = p
                    dirty = True
                if dirty:
                    self.cs1.particle_q.assign(pq); self.cs1.particle_qd.assign(pqd)
            self.cs0, self.cs1 = self.cs1, self.cs0
        self._prev_q = new_q.copy()
        self._tick += 1
        for _a in (0, 1):
            self.tip_xyz[_a] = new_q[self.robot.bodies[self.pair.prefixes[_a] + '_tool_tip_link']][:3].copy()
        if self.welds_enabled and self.seam_on.any():
            self._tear_update(new_q)
        if self._phase_name == 'release' and self.attach[0] is None and not self._locked.any():
            cur = self.cs0.particle_q.numpy()[self.flap_ids]
            if self._pf is not None:
                mv = np.linalg.norm(cur - self._pf, axis=1).max() * 1000.
                self._calm = self._calm + 1 if mv < self.REST_LOCK_SPEED else 0
                if self._calm >= self.REST_LOCK_TICKS:
                    self._locked[:] = True; self.rest_lock_tick = self._tick
                    qd = self.cs0.particle_qd.numpy(); qd[self.flap_ids] = 0.; self.cs0.particle_qd.assign(qd)
                    self._set_inv_mass()
            self._pf = cur
        if self.MEASURE and self._phase_name in self.log_phase:
            self.flap_log.append((self._phase_name, self.cs0.particle_q.numpy()[self.flap_ids].copy()))
        if self.MEASURE:
            if getattr(self, 'meter', None) is None or self.meter.env is not self:
                self.meter = PairMeter(self)
            self.meter.tick(getattr(self, '_phase_name', 'settle'))

    def _weld_update(self, pq, pqd):
        """After a VBD substep: break welds whose edge to a free neighbour is over-stretched, snap the rest back to their anchors."""
        fp = pq[self.flap_ids]
        e = self.flap_edges
        stretch = getattr(self, '_edge_stretch', None)
        if stretch is None or stretch.rest_ref is not self.flap_edge_rest or stretch.threshold != self.STRETCH_BREAK:
            stretch = self._edge_stretch = _EdgeStretch(e, self.flap_edge_rest, self.STRETCH_BREAK)
        ratio, over = stretch(fp)
        free = ~self.weld_on | self._pinned_mask()[self.flap_ids]
        self.stat['max_stretch'] = max(self.stat['max_stretch'], float(ratio.max()))
        # edge (i, j) with j free and i welded, stretched: break i
        for u, v in ((0, 1), (1, 0)):
            sel = (over & free[e[:, v]] & self.weld_on[e[:, u]] & ~self._pinned_mask()[self.flap_ids][e[:, u]]
                   & ~self.seam_on[e[:, u]])
            br = e[sel, u]
            if len(br):
                self.stat['breaks'] += int((self.weld_on[br]).sum())
                self.weld_on[br] = False
        on = self.weld_on & ~self._pinned_mask()[self.flap_ids]
        pq[self.flap_ids[on]] = self._anchors(pq)[on]; pqd[self.flap_ids[on]] = 0.

    def jaw_boxes_world(self, qk=None, arm=None):
        qk = self.robot.state.body_q.numpy() if qk is None else qk
        out = []
        for (b, sx, h), a in zip(self._jb, self._jb_arm):
            if arm is not None and a != arm:
                continue
            pose = qk[b]; Rm = Rotation.from_quat(pose[3:]).as_matrix()
            out.append((pose[:3] + Rm @ sx[:3], Rm @ Rotation.from_quat(sx[3:]).as_matrix(), h))
        return out

    def _tear_update(self, new_q):
        """Causal seam release driven by the right tool tip (see TEAR_* constants). Not a fracture simulation."""
        tip = self.tip_xyz[0]
        P = self.flap_rest[self.seam_order]; sP = self.seam_s
        win = np.flatnonzero((sP >= self.tear_progress - 0.012) & (sP <= self.tear_progress + self.TEAR_ADV))
        d = np.linalg.norm(P[win, :2] - tip[:2], axis=1)
        j = int(d.argmin()); i = int(win[j])
        inserted = (tip[2] - self.surface_z(tip[0], tip[1])) <= self.TEAR_TOUCH
        lo, hi = max(i - 1, 0), min(i + 1, len(sP) - 1)
        t = P[hi, :2] - P[lo, :2]; t /= np.linalg.norm(t) + 1e-12
        rel = tip[:2] - P[i, :2]
        near = d[j] < self.TEAR_DIST
        if i == len(sP) - 1:              # past the end of the seam the tip still counts while it stays on the extension of the end tangent (within 30 mm)
            along = float(rel @ t); lat = float(np.linalg.norm(rel - along * t))
            near = near or (lat < self.TEAR_DIST and 0 < along < 0.03)
        if near and inserted:
            arc = sP[i] + float(rel @ t)                          # beyond the last point this extrapolates along the end tangent
            if self.tear_started_tick is None:
                self.tear_started_tick = self._tick
            self.tear_progress = max(self.tear_progress, arc)
            brk_s = self.seam_on[self.seam_order]
            front = float(sP[~brk_s].max()) if (~brk_s).any() else 0.0
            self.tear_log.append((self._tick, self.tear_progress, front))
        live = self.seam_on[self.seam_order]
        brk = live & (self.seam_s + self.seam_lag <= self.tear_progress - self.TEAR_LAG)
        if brk.any():
            ids = self.seam_order[brk]
            self.seam_on[ids] = False
            self.seam_break_tick[ids] = self._tick
            tab = self.flap_row[ids] < self.STRIP['tab_rows']
            self.weld_on[ids[tab]] = False          # tab-row boundary becomes part of the free tab; elsewhere the bond turns into an ordinary (peelable) weld

    def tear_fraction(self):
        return float(1.0 - self.seam_on[self.seam_order].mean())

    def seam_opening(self):
        """Render only. Per flap particle: (gap, curl) in scene units, advancing with simulated ticks since its bond was released: the split is zero at the
        tip, opens within about 5 mm behind it (tau 30 ticks) and keeps widening slowly (25 % over 6 s) as the edges relax; curl rises with tau 45 ticks."""
        t = np.maximum(self._tick - self.seam_break_tick, 0).astype(float)
        on = self.seam_break_tick >= 0
        g = (1. - np.exp(-t / 30.)) + 0.25 * np.minimum(t / 1500., 1.)
        c = 1. - np.exp(-t / 45.)
        return np.where(on, self.seam_gap * g, 0.), np.where(on, self.seam_curl * c, 0.)

    def front_min_row(self):
        w = np.flatnonzero(self.weld_on)
        return int(self.flap_row[w].min()) if len(w) else self.flap_rows

    def surface_z(self, x, y):
        """Height of the undeformed grape top surface above world (x, y) (bisection on grape_sdf)."""
        lo, hi = self.gC[2], self.gC[2] + 2 * self.GRAPE['c']
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self.grape_sdf(np.array([x, y, mid])) > 0: hi = mid
            else: lo = mid
        return 0.5 * (lo + hi)

    def _set_inv_mass(self):
        mask = self._pinned_mask().copy()
        mask[self.flap_ids[self._locked]] = True
        inv = np.where(mask, 0., self._inv_mass0).astype(np.float32)
        self.cmodel.particle_inv_mass.assign(inv)

    def grasp_attach(self, arm, radius=None, ids=None):
        super().grasp_attach(arm, radius, ids)
        if self.attach[arm] is not None:
            self.weld_on[np.asarray(self.attach[arm]['ids']) - self.flap_start] = False

    # ------------------------------------------------------------------ queries
    def cloth_pos(self):
        return self.cs0.particle_q.numpy()

    def grape_pos(self):
        return self.cs0.particle_q.numpy()[self.grape_start:self.grape_start + self.n_grape]

    def flap_pos(self):
        return self.cs0.particle_q.numpy()[self.flap_ids]

    def grape_sdf(self, p):
        """First-order signed distance (scene units, + outside) of points to the undeformed grape ellipsoid (rigid frame)."""
        g = self.GRAPE
        l = (np.asarray(p) - self.gC) @ self.gR
        ax = np.array([g['a'], g['a'], g['c']])
        k = np.sqrt(((l / ax) ** 2).sum(-1))
        grad = np.linalg.norm(l / ax ** 2, axis=-1)
        return (k - 1.) * k / np.maximum(grad, 1e-9)

    def grape_normal(self, p):
        g = self.GRAPE
        l = (np.asarray(p) - self.gC) @ self.gR
        n = l / np.array([g['a'], g['a'], g['c']]) ** 2
        n = n / np.linalg.norm(n)
        return self.gR @ n

    def meridian_up(self, p):
        """Unit tangent at world point p along the meridian toward the grape apex."""
        g = self.GRAPE
        l = (np.asarray(p) - self.gC) @ self.gR
        r = np.hypot(l[0], l[1]); psi = np.arctan2(r / g['a'], l[2] / g['c'])
        phi = np.arctan2(l[1], l[0])
        d = np.array([g['a'] * np.cos(psi) * np.cos(phi), g['a'] * np.cos(psi) * np.sin(phi), -g['c'] * np.sin(psi)])
        return self.gR @ (-d / np.linalg.norm(d))

    def front_rows(self):
        """Number of leading strip rows that are completely free (tab, pinned or broken welds)."""
        rows = self.flap_rows; cols = self.flap_cols
        free = (~self.weld_on | self._pinned_mask()[self.flap_ids]).reshape(rows, cols)
        k = 0
        while k < rows and free[k].all():
            k += 1
        return k

    def _get_obs(self):
        pos = self.flap_pos()
        return {'observation': np.r_[self.pair.observation(), pos.mean(0)], 'achieved_goal': pos.mean(0),
                'desired_goal': self.goal.copy()}

    # --------------------------------------------------------------- predicate
    def evaluate(self):
        fp = self.flap_pos(); gp = self.grape_pos()
        if not (np.isfinite(fp).all() and np.isfinite(gp).all()):
            return dict(success=False, finite=False, lifted_area_frac=float('nan'))
        h = self.grape_sdf(fp)
        free = ~self.weld_on
        lifted = free & (h >= self.H_LIFT)
        frac = float(self.flap_area_w[lifted].sum() / self.flap_area_w.sum())
        detached = float(self.flap_area_w[free].sum() / self.flap_area_w.sum())
        att = self.attach[0]
        tool_ok = bool(att is not None and np.linalg.norm(fp[np.asarray(att['ids']) - self.flap_start].mean(0) - self.tip_pos(0)) < 0.02)
        disp = float(np.linalg.norm(gp.mean(0) - self.grape_c0))
        intact = bool(np.linalg.norm(fp - self.gC, axis=1).max() < 0.35)
        ok = strip_ok(frac, tool_ok, disp, intact, self.AREA_FRAC, self.GRAPE_DISP_MAX)
        self._hold, self.success_latched = latch(self._hold, ok, self.success_latched, self.HOLD_ACTIONS)
        return dict(success=self.success_latched, now=ok, tear_fraction=self.tear_fraction(), finite=True, lifted_area_frac=frac, detached_area_frac=detached,
                    tool_holds_strip=tool_ok, grape_disp=disp, front_rows=self.front_rows(), welds_left=int(self.weld_on.sum()),
                    max_edge_stretch=float(self.stat['max_stretch']), min_flap_sdf_mm=float(h.min() * 1000))

    def tip_pos(self, arm):
        return self.robot.link_pose(self.pair.prefixes[arm] + '_tool_tip_link')[:3]

    def step(self, action):
        obs, _, done, info = super().step(action)
        fl = info['flags']
        if self._phase_name == 'release' and np.isfinite(self.flap_pos()).all():
            self.release_log.append(self.flap_pos().copy())
        info['is_success'] = bool(fl['success']); info['finite'] = bool(fl.get('finite', True))
        return obs, 0., done, info

    def evaluate_flags(self):
        return self.evaluate()

    # ------------------------------------------------------------ runner hooks
    def get_oracle_action(self, obs):
        if getattr(self, '_oracle_env', None) is not self.robot:
            self._oracle = GrapePeelOracle(self); self._oracle.RELEASE = self.ORACLE_RELEASE; self._oracle.HOLD_N = self.ORACLE_HOLD_N; self._oracle_env = self.robot; self.release_log = []
        return self._oracle.get_oracle_action(obs)

    @property
    def _phase_name(self):
        o = getattr(self, '_oracle', None)
        return o.stage if o is not None else 'settle'

    def plan_finished(self):
        o = getattr(self, '_oracle', None)
        return bool(o is not None and o.done)

    def episode_report(self):
        out = {'weld_breaks': self.stat['breaks'], 'max_edge_stretch': self.stat['max_stretch'],
               'oracle_stalls': [e for e in getattr(getattr(self, '_oracle', None), 'events', []) if e[0] in ('stall', 'peel_stuck')]}
        if getattr(self, 'meter', None):
            out['insertion'] = self.meter.report()
        log = getattr(self, 'release_log', [])
        if len(log) >= 22:
            L = np.array(log); T = self.PLATFORM_TOP
            out['rest'] = {'actions_after_release': len(L),
                           'drift_last_4s_mm_max': float(np.linalg.norm(L[-1] - L[-21], axis=1).max() * 1000),   # any particle, position now vs 4 s ago
                           'step_last_4_actions_mm_max': float(np.abs(np.diff(L[-5:], axis=0)).max() * 1000),
                           'min_z_over_platform_mm': float((L[..., 2].min() - T) * 1000),
                           'min_grape_sdf_mm': float(self.grape_sdf(L.reshape(-1, 3)).min() * 1000),
                           'final_centroid_height_over_platform_mm': float((L[-1][:, 2].mean() - T) * 1000), 'finite': bool(np.isfinite(L).all())}
        vib = {}
        for ph in self.log_phase:
            A = np.array([q for n, q in getattr(self, 'flap_log', []) if n == ph])
            if len(A) > 3:
                d = np.linalg.norm(np.diff(A, axis=0), axis=2) * 1000          # mm per 1/240 s tick, per particle
                vib[ph] = {'ticks': int(len(A)), 'step_rms_mm': float(np.sqrt((d ** 2).mean())), 'step_max_mm': float(d.max()),
                           'peak_speed_mm_per_s': float(d.max() * 240.), 'rms_speed_mm_per_s': float(np.sqrt((d ** 2).mean()) * 240.)}
        if vib: out['strip_vibration'] = vib
        out['rest_lock'] = {'engaged': self.rest_lock_tick is not None, 'ticks_after_release_start': None if (self.rest_lock_tick is None or getattr(getattr(self, '_oracle', None), 'release_tick', None) is None) else self.rest_lock_tick - self._oracle.release_tick}
        TL = np.array(getattr(self, 'tear_log', []))
        causal = {}
        if len(TL) > 100:
            lead = TL[:, 2] - TL[:, 1]
            started = TL[:, 2] > 0
            w_stats = {}
            for w in (96, 240):
                ratios = []
                for k in range(w, len(TL), 24):
                    dt_ = TL[k, 1] - TL[k - w, 1]; df = TL[k, 2] - TL[k - w, 2]
                    if dt_ > 0.004 and started[k - w]: ratios.append(df / dt_)
                w_stats[w] = (float(max(ratios)) if ratios else None, float(np.mean(ratios)) if ratios else None)
            causal = {'ticks_logged': int(len(TL)), 'max_front_minus_tip_mm': float(lead.max() * 1000), 'mean_front_lag_behind_tip_mm': float(-lead[started].mean() * 1000),
                      'min_front_lag_behind_tip_mm_after_first_release': float(-lead[started].max() * 1000),
                      'front_over_tip_speed_0.4s_windows_max': w_stats[96][0], 'front_over_tip_speed_0.4s_windows_mean': w_stats[96][1],
                      'front_over_tip_speed_1.0s_windows_max': w_stats[240][0], 'front_over_tip_speed_1.0s_windows_mean': w_stats[240][1],
                      'total_front_travel_over_total_tip_travel': float(TL[-1, 2] / max(TL[-1, 1], 1e-9)), 'never_ahead': bool(lead.max() <= 1e-9)}
        out['tear_causality'] = causal
        out['tear'] = {'fraction_at_tab_grasp': getattr(getattr(self, '_oracle', None), 'tear_fraction_at_grasp', None),
                       'tear_actions': getattr(getattr(self, '_oracle', None), 'tear_actions', None),
                       'tear_start_tick': self.tear_started_tick, 'seam_length_mm': self.seam_total * 1000}
        return out


from newton.solvers import SolverVBD  # noqa: E402


class PairMeter:
    """Per-tick meter for GrapePeel. Tool insertion into the grape is INTENDED here, so it is measured as insertion, not as a violation.
    Per phase and per arm: tip depth below the grape surface (scene mm, + inside; rigid undeformed spheroid), deepest jaw-pad corner depth, insertion path
    length of the tip (tip depth > 0) split into 'skin' (<= SKIN_T) and 'flesh'; wrist (yaw link) depth; grape max particle displacement (stability), finite flag.
    Still checked: left/right jaw boxes against each other (min separation), jaw boxes against the platform (min corner height), flap particles against
    the grape surface (rigid proxy and deformed surface) and flap against jaws (information only; the strip IS the skin the tip enters)."""

    def __init__(self, env):
        from vantage.validation.penetration_meter import box_shapes
        self.env = env; m = env.cmodel; self.m = m
        names = env.robot.model.body_label
        self.jaw_bodies = {i for i, n in enumerate(names) if n.split('/')[-1].split('_tool_')[-1] in ('gripper1_link', 'gripper2_link')}
        self.sb = m.shape_body.numpy(); self.sx = m.shape_transform.numpy(); self.half = m.shape_scale.numpy()
        self.shapes = list(env.jaw_box_shapes)
        self.label = [names[self.sb[i]].split('/')[-1] for i in self.shapes]
        self.arm_of = [0 if l.startswith('psm_') else 1 for l in self.label]
        self.rows = []; self.prev_tip = [None, None]
        self.corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)

    def _corners(self, i, bq):
        from vantage.validation.penetration_meter import world_xf
        from scipy.spatial.transform import Rotation as Rot
        xf = world_xf(bq[self.sb[i]], self.sx[i])
        return xf[:3] + (self.corners * self.half[i]) @ Rot.from_quat(xf[3:]).as_matrix().T, xf

    def tick(self, phase):
        from vantage.validation.penetration_meter import sd_box
        e = self.env; q = e.cs0.particle_q.numpy(); bq = e.robot.state.body_q.numpy()
        gp = q[e.grape_start:e.grape_start + e.n_grape].astype(np.float64); fp = q[e.flap_ids].astype(np.float64)
        row = {'phase': phase, 'finite': bool(np.isfinite(fp).all() and np.isfinite(gp).all())}
        T = e.PLATFORM_TOP
        cs = {}; xfs = {}
        for k, i in enumerate(self.shapes):
            cs[k], xfs[k] = self._corners(i, bq)
        for arm in (0, 1):
            tip = e.tip_xyz[arm]
            depth_tip = float(-e.grape_sdf(tip) * 1000)
            ks = [k for k in cs if self.arm_of[k] == arm]
            jaw_depth = float(max(-e.grape_sdf(cs[k]).min() * 1000 for k in ks))
            yaw = e.robot.link_pose(e.pair.prefixes[arm] + '_tool_yaw_link')[:3]
            step = 0. if self.prev_tip[arm] is None else float(np.linalg.norm(tip - self.prev_tip[arm]) * 1000)
            self.prev_tip[arm] = tip.copy()
            row[f'tip{arm}'] = depth_tip; row[f'jaw{arm}'] = jaw_depth; row[f'wrist{arm}'] = float(-e.grape_sdf(yaw) * 1000)
            row[f'skin{arm}'] = step if 0 < depth_tip <= e.SKIN_T * 1000 else 0.; row[f'flesh{arm}'] = step if depth_tip > e.SKIN_T * 1000 else 0.
        # left vs right jaw boxes (corner + face-centre samples of one against the other's signed distance), and platform
        sep = np.inf; zmin = np.inf
        pts = {k: np.vstack([cs[k], np.mean(cs[k].reshape(2, 2, 2, 3), axis=0).reshape(-1, 3)]) for k in cs}
        for k in cs:
            zmin = min(zmin, cs[k][:, 2].min() - T)
            for k2 in cs:
                if self.arm_of[k] == 0 and self.arm_of[k2] == 1:
                    sep = min(sep, float(sd_box(pts[k], xfs[k2], self.half[self.shapes[k2]]).min()),
                              float(sd_box(pts[k2], xfs[k], self.half[self.shapes[k]]).min()))
        row['tool_tool_sep'] = sep * 1000; row['jaw_platform'] = zmin * 1000
        h = e.grape_sdf(fp) * 1000
        disp = e._anchors(q, clamp=False) - e.flap_rest
        nrm = (fp - e.gC) @ e.gR; ax = np.array([e.GRAPE['a'], e.GRAPE['a'], e.GRAPE['c']]); nrm = (nrm / ax ** 2); nrm = (nrm / np.linalg.norm(nrm, axis=1, keepdims=True)) @ e.gR.T
        dn = np.einsum('ij,ij->i', disp, nrm) * 1000
        row['flap_grape_rigid'] = float(max(0., -h.min())); row['flap_grape_deformed'] = float(max(0., -(h - dn).min()))
        pinned = e._pinned_mask()[e.flap_ids]
        fj = 0.
        for k, i in enumerate(self.shapes):
            sf = sd_box(fp[~pinned], xfs[k], self.half[i]) * 1000
            fj = max(fj, float(max(0., -sf.min())) if len(sf) else 0.)
        row['flap_jaw'] = fj
        gr = getattr(e, 'grape_rest', None)
        row['grape_max_particle_disp'] = 0. if gr is None else float(np.linalg.norm(gp - gr, axis=1).max() * 1000)
        row['grape_centroid_disp'] = 0. if gr is None else float(np.linalg.norm(gp.mean(0) - e.grape_c0) * 1000)
        self.rows.append(row)

    def report(self):
        e = self.env
        out = {'note': 'insertion is intended in this task; depths are scene mm below the rigid undeformed grape spheroid (+ inside)', 'skin_thickness_mm': e.SKIN_T * 1000,
               'envelope': {'tip_depth_max_mm': e.INSERT_TIP_MAX * 1000, 'jaw_corner_depth_max_mm': e.INSERT_JAW_MAX * 1000, 'grape_thickness_mm': 2 * e.GRAPE['a'] * 1000},
               'phases': {}}
        for ph in sorted({r['phase'] for r in self.rows}):
            r = [x for x in self.rows if x['phase'] == ph]
            d = {'ticks': len(r)}
            for arm, nm in ((0, 'right'), (1, 'left')):
                d[nm] = {'tip_depth_max_mm': round(max(x[f'tip{arm}'] for x in r), 3), 'jaw_corner_depth_max_mm': round(max(x[f'jaw{arm}'] for x in r), 3),
                         'wrist_depth_max_mm': round(max(x[f'wrist{arm}'] for x in r), 3),
                         'insertion_path_mm_in_skin': round(sum(x[f'skin{arm}'] for x in r), 2), 'insertion_path_mm_in_flesh': round(sum(x[f'flesh{arm}'] for x in r), 2),
                         'ticks_inserted': sum(x[f'tip{arm}'] > 0 for x in r)}
            d['tool_tool_min_separation_mm'] = round(min(x['tool_tool_sep'] for x in r), 3)
            d['jaw_min_height_over_platform_mm'] = round(min(x['jaw_platform'] for x in r), 3)
            d['flap_vs_grape_rigid_max_depth_mm'] = round(max(x['flap_grape_rigid'] for x in r), 3)
            d['flap_vs_grape_deformed_max_depth_mm'] = round(max(x['flap_grape_deformed'] for x in r), 3)
            d['flap_vs_jaw_max_depth_mm_info'] = round(max(x['flap_jaw'] for x in r), 3)
            d['grape_max_particle_disp_mm'] = round(max(x['grape_max_particle_disp'] for x in r), 3)
            d['grape_centroid_disp_mm'] = round(max(x['grape_centroid_disp'] for x in r), 3)
            out['phases'][ph] = d
        P = list(out['phases'].values())
        out['overall'] = {'right_tip_depth_max_mm': max(p['right']['tip_depth_max_mm'] for p in P), 'right_jaw_corner_depth_max_mm': max(p['right']['jaw_corner_depth_max_mm'] for p in P),
                          'left_tip_depth_max_mm': max(p['left']['tip_depth_max_mm'] for p in P), 'left_jaw_corner_depth_max_mm': max(p['left']['jaw_corner_depth_max_mm'] for p in P),
                          'right_wrist_depth_max_mm': max(p['right']['wrist_depth_max_mm'] for p in P),
                          'right_insertion_path_mm': round(sum(p['right']['insertion_path_mm_in_skin'] + p['right']['insertion_path_mm_in_flesh'] for p in P), 2),
                          'tool_tool_min_separation_mm': min(p['tool_tool_min_separation_mm'] for p in P), 'jaw_min_height_over_platform_mm': min(p['jaw_min_height_over_platform_mm'] for p in P),
                          'grape_max_particle_disp_mm': max(p['grape_max_particle_disp_mm'] for p in P), 'grape_centroid_disp_mm': max(p['grape_centroid_disp_mm'] for p in P),
                          'flap_vs_grape_deformed_max_depth_mm': max(p['flap_vs_grape_deformed_max_depth_mm'] for p in P),
                          'flap_vs_grape_rigid_max_depth_mm': max(p['flap_vs_grape_rigid_max_depth_mm'] for p in P)}
        ov = out['overall']
        out['envelope_ok'] = bool(ov['right_tip_depth_max_mm'] <= e.INSERT_TIP_MAX * 1000 and ov['right_jaw_corner_depth_max_mm'] <= e.INSERT_JAW_MAX * 1000
                                  and ov['left_jaw_corner_depth_max_mm'] <= e.INSERT_JAW_MAX * 1000 and ov['right_wrist_depth_max_mm'] <= 0.
                                  and ov['tool_tool_min_separation_mm'] > 0 and ov['jaw_min_height_over_platform_mm'] > -0.5 and ov['grape_centroid_disp_mm'] <= e.GRAPE_DISP_MAX * 1000)
        out['finite'] = all(r['finite'] for r in self.rows)
        return out


class GrapePeelOracle(_OracleBase):
    """Closed-loop scripted oracle (generator of ten-value actions). Arm 0 (psm, y>0, image right) tears and peels, arm 1 (psm2) steadies.

    left : hover over a point on the grape's front-left shoulder, jaws aligned with the contour, descend until the pad bottoms are
           PRESS below the highest grape point under their footprint and rest there (finite-aperture jaws; the grape is ~10x wider than the jaw gap, so
           this is a press, not a clamp).
    right: TEAR  - touch down on the strip's seam (its perimeter except the tab end: left edge down, far end across, right edge up) and drag the
                   tip along it at TEAR_V per action; the env releases the seam bonds behind the tip (GrapePeel._tear_update).
           GRASP - hover over the tab, descend so the pad bottoms are 3.5 mm over the cloth, weld-grasp the central tab particles.
           PEEL  - each action the held patch target is placed from the live state: first welded row + (free strip length + PEEL_OVER (+ creep when the
                   front does not advance)) along a direction PEEL_ANGLE out of the surface, at <= VMAX per action.
           CLEAR/HOLD/RELEASE - carry the freed strip outward and up, hold, optionally release and rest.
    """
    PEEL_ANGLE = np.deg2rad(55.)
    PEEL_OVER = 0.004
    VMAX = 0.008
    TEAR_V = 0.008
    TEAR_CATCHUP = None            # None = validated behaviour. A number (scene units) re-aims the tip at the seam point at the current tear progress when the progress lags the waypoint arc by more than this (toy-dataset fix round)
    APPROACH_V = 0.03
    TOL = 0.0035
    RELEASE = False
    HOLD_N = 4
    MAXPEEL = 90
    CLEAR_OUT = 0.03
    CLEAR_UP = 0.02
    PRESS = 0.002
    FOOT_ALONG = 0.0126     # half length of the closed-jaw pad footprint along the jaw axis (pad pair), measured: pad bottoms +-5.6 mm + 7 mm pads
    FOOT_ACROSS = 0.0045
    REST_ACTIONS = 25       # 5 s

    def __init__(self, env):
        super().__init__(env)
        self.done = False
        self.stage = 'approach'
        self.yaw_target = [None, None]
        self.stage_actions = {}
        self.tear_actions = None
        self.tear_fraction_at_grasp = None
        self.gen = self._script()

    def get_oracle_action(self, obs):
        try:
            return next(self.gen)
        except StopIteration:
            self.done = True
            return np.r_[np.zeros(4), -1., np.zeros(4), -1.] if self.env.attach[0] is not None else np.r_[np.zeros(4), 1., np.zeros(4), -1.]

    def move(self, targets, jaws, vmax):
        self.stage_actions[self.stage] = self.stage_actions.get(self.stage, 0) + 1
        o = self.env.pair.observation()
        a = np.zeros(10)
        for arm in range(2):
            a[arm * 5 + 4] = jaws[arm]
            if targets[arm] is None:
                continue
            eef = o[arm * 7:arm * 7 + 3]
            d = (np.asarray(targets[arm]) + [0, 0, self.TIP_TO_EEF] - eef) / .01 / S
            n = np.linalg.norm(d)
            lim = vmax / (.01 * S)
            if n > lim:
                d = d / n * lim
            a[arm * 5:arm * 5 + 3] = d
        for arm in range(2):
            if self.yaw_target[arm] is not None:
                a[arm * 5 + 3] = float(np.clip(wrap(self.yaw_target[arm] - o[arm * 7 + 5]) / np.deg2rad(30.), -1, 1))
        return a

    def go(self, targets, jaws, vmax=None, tol=None, maxn=30):
        vmax = self.APPROACH_V if vmax is None else vmax
        tol = self.TOL if tol is None else tol
        for _ in range(maxn):
            if all(t is None or np.linalg.norm(self.tip(arm) - t) < tol for arm, t in enumerate(targets)):
                return True
            yield self.move(targets, jaws, vmax)
        self.events.append(('stall', self.stage, maxn, [None if t is None else np.round(t, 4).tolist() for t in targets]))
        return False

    def hold(self, n, jaws, targets=None):
        for _ in range(n):
            yield self.move(targets or [None, None], jaws, 0.0)

    def foot_z(self, xy, axis_dir):
        """Highest grape surface point under the closed-jaw pad footprint centred on xy with its long axis along axis_dir (unit xy)."""
        e = self.env
        u = np.asarray(axis_dir[:2], float); u = u / np.linalg.norm(u); v = np.array([-u[1], u[0]])
        zs = [e.surface_z(*(np.asarray(xy[:2]) + u * a + v * b)) for a in (-self.FOOT_ALONG, 0., self.FOOT_ALONG) for b in (-self.FOOT_ACROSS, self.FOOT_ACROSS)]
        return max(zs)

    def _script(self):
        e = self.env
        o = e.pair.observation()
        yaw0 = [float(o[5]), float(o[12])]
        cols, rows = e.flap_cols, e.flap_rows
        rf = e.flap_rest.reshape(rows, cols, 3)
        r_cloth = e.FLAP['radius']
        # ---------------- left: contour-aligned press point on the front-left shoulder
        self.stage = 'approach'
        psiL, phiL = 1.0, np.deg2rad(-75.)
        pl = e.gC + e.gR @ e._ell_point(psiL, phiL)
        radial = pl[:2] - e.gC[:2]
        contour = np.array([-radial[1], radial[0]]); contour /= np.linalg.norm(contour)
        self.yaw_target[1] = wrap(yaw0[1] + np.pi / 2 + float(np.arctan2(contour[1], contour[0])))
        zL = self.foot_z(pl, contour) - self.PRESS
        left_hover = np.r_[pl[:2], zL + 0.03]; left_touch = np.r_[pl[:2], zL]
        # ---------------- right: seam path, jaw axis along the strip at the tab
        tdir = rf[2].mean(0) - rf[0].mean(0); tdir[2] = 0; tdir /= np.linalg.norm(tdir)
        ang = float(np.arctan2(tdir[1], tdir[0]))
        self.yaw_target[0] = wrap(yaw0[0] + np.pi / 2 + ang)
        P = e.flap_rest[e.seam_order]
        def cyaw(xy):                       # jaw axis along the contour at xy: the flat pad bottoms sit level on the curved surface
            rad = np.asarray(xy[:2]) - e.gC[:2]; c = np.array([-rad[1], rad[0]])
            return wrap(yaw0[0] + np.pi / 2 + float(np.arctan2(c[1], c[0])))
        # waypoints along the seam, tip centre TEAR_DEPTH below the grape surface (skin + 0.75 mm of flesh), plus overshoot past the end so the
        # tip passes the last bond (the front stays TEAR_LAG behind the tip, so completion needs the tip beyond the end)
        wps = []; last = -1.0
        for k in range(len(P)):
            if e.seam_s[k] - last >= 0.005 or k == len(P) - 1:
                wps.append((np.r_[P[k][:2], e.surface_z(*P[k][:2]) - e.TEAR_DEPTH], float(e.seam_s[k]))); last = e.seam_s[k]
        tend = P[-1][:2] - P[-3][:2]; tend /= np.linalg.norm(tend)
        for extra in (0.004, 0.008):
            xy = P[-1][:2] + tend * extra
            wps.append((np.r_[xy, e.surface_z(*xy) - e.TEAR_DEPTH], e.seam_total + extra))
        rs = np.random.RandomState(int(abs(e.seam_gap.sum()) * 1e7) % (2 ** 31))
        ph = rs.uniform(0, 2 * np.pi, 2)
        vscale = [0.75 + 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * sw / 0.05 + ph[0]) * 0.7 + 0.3 * np.sin(2 * np.pi * sw / 0.017 + ph[1])) for _, sw in wps]
        corners = [e.seam_s[rows - 1], e.seam_s[rows - 1 + cols - 1]]
        self.yaw_target[0] = cyaw(wps[0][0])
        hover_r = wps[0][0] + np.array([0, 0, 0.06])
        yield from self.go([hover_r, left_hover], [-1., -1.])
        yield from self.go([hover_r, None], [-1., -1.])
        for _ in range(8):
            if abs(wrap(self.yaw_target[0] - e.pair.observation()[5])) < .05 and abs(wrap(self.yaw_target[1] - e.pair.observation()[12])) < .05:
                break
            yield self.move([None, None], [-1., -1.], 0.)
        self.stage = 'steady'
        yield from self.go([None, left_touch], [-1., -1.], vmax=0.008, tol=0.0015, maxn=25)
        yield from self.hold(2, [-1., -1.], [None, left_touch])
        # ---------------- tear: touch down on the start of the seam and drag along it
        self.stage = 'tear'
        yield from self.go([wps[0][0], None], [-1., -1.], vmax=0.01, tol=0.0015, maxn=15)       # puncture: the tip goes down into the skin at the start of the seam
        for k, (w, sw) in enumerate(wps):
            self.yaw_target[0] = cyaw(w)
            yield from self.go([w, None], [-1., -1.], vmax=self.TEAR_V * vscale[k], tol=0.003, maxn=8)
            if self.TEAR_CATCHUP is not None:
                for _retry in range(3):
                    if e.tear_progress >= sw - self.TEAR_CATCHUP or sw > e.seam_total:
                        break
                    kk = int(min(np.searchsorted(e.seam_s, e.tear_progress + 0.003), len(P) - 1))
                    xy = P[kk][:2]
                    self.events.append(('tear_catchup', k, float(e.tear_progress), float(sw)))
                    yield from self.go([np.r_[xy, e.surface_z(*xy) - e.TEAR_DEPTH], None], [-1., -1.], vmax=0.6 * self.TEAR_V, tol=0.0015, maxn=6)
            if any(abs(sw - c) < 0.0025 for c in corners):
                yield from self.hold(1, [-1., -1.], [w, None])                                # tool dwells at the two far corners
        for extra in (0.012, 0.016, 0.020, 0.024):      # keep going past the end until every bond is released (the front trails the tip by 3-6 mm; seeds 20 and 21 stopped at 97 %)
            if e.tear_fraction() >= 1.0:
                break
            xy = P[-1][:2] + tend * extra
            yield from self.go([np.r_[xy, e.surface_z(*xy) - e.TEAR_DEPTH], None], [-1., -1.], vmax=0.5 * self.TEAR_V, tol=0.0015, maxn=8)
        yield from self.hold(1, [-1., -1.])
        self.tear_actions = self.stage_actions.get('tear', 0)
        self.tear_fraction_at_grasp = e.tear_fraction()
        yield from self.go([self.tip(0) + np.array([0, 0, 0.03]), None], [-1., -1.], vmax=0.01, tol=0.004, maxn=4)
        # ---------------- grasp the tab, jaw axis turned across the slope (along the contour) so the flat pad bottoms sit level on the tab
        self.stage = 'grasp'
        cdir = np.array([-tdir[1], tdir[0]])
        self.yaw_target[0] = wrap(yaw0[0] + np.pi / 2 + float(np.arctan2(cdir[1], cdir[0])))
        for _ in range(8):
            if abs(wrap(self.yaw_target[0] - e.pair.observation()[5])) < .05:
                break
            yield self.move([None, None], [-1., -1.], 0.)
        mid = cols // 2
        tab_ids_local = [i * cols + j for i in (0, 1) for j in range(mid - 2, mid + 2)]
        tabp = e.flap_pos()[tab_ids_local]
        pinch = tabp.mean(0)
        low = np.r_[pinch[:2], e.surface_z(*pinch[:2]) - e.GRASP_DEPTH]     # tip 1 mm into the surface under the tab
        yield from self.go([np.r_[pinch[:2], low[2] + 0.02], None], [-1., -1.], vmax=0.02, tol=0.004)
        yield from self.go([low, None], [-1., -1.], vmax=0.006, tol=0.0015, maxn=15)
        yield from self.hold(2, [-1., -1.], [low, None])
        e.grasp_attach(0, ids=e.flap_ids[tab_ids_local])
        self.events.append(('grasp', None if e.attach[0] is None else len(e.attach[0]['ids'])))
        if e.attach[0] is None:
            return
        # ---------------- peel
        self.stage = 'peel'
        s_rows = e.strip_s
        patch_s = float(s_rows[:2].mean())
        creep = 0.0; last_k = -1; last_w = int(e.weld_on.sum()); stag = 0
        for it in range(self.MAXPEEL):
            k = e.front_min_row()
            if k >= rows:
                break
            w_now = int(e.weld_on.sum()); stag = 0 if w_now != last_w else stag + 1; last_w = w_now
            if stag >= (6 if e.success_latched else 25):      # the front is stuck (seed 21 left a few welded particles and pulling on them went NaN): stop pulling, carry what is free
                self.events.append(('peel_stuck', it, w_now)); break
            creep = 0.0 if k != last_k else min(creep + 0.0015, 0.02); last_k = k
            front = e.flap_pos().reshape(rows, cols, 3)[k].mean(0)
            L = float(s_rows[k] - patch_s) + self.PEEL_OVER + creep
            n = e.grape_normal(front); b = e.meridian_up(front)
            tgt_patch = front + L * (np.cos(self.PEEL_ANGLE) * b + np.sin(self.PEEL_ANGLE) * n)
            tip = self.tip(0) + (tgt_patch - self.patch(0))
            yield self.move([tip, None], [-1., -1.], self.VMAX)
        self.stage = 'clear'
        out = self.patch(0) - e.gC; out[2] = 0; out /= np.linalg.norm(out)
        goal = self.patch(0) + out * self.CLEAR_OUT + np.array([0., 0., self.CLEAR_UP])
        for _ in range(14):
            if np.linalg.norm(goal - self.patch(0)) < 0.002:
                break
            yield self.move([self.tip(0) + (goal - self.patch(0)), None], [-1., -1.], self.VMAX)
        self.stage = 'hold'
        yield from self.hold(self.HOLD_N, [-1., -1.])
        if self.RELEASE:
            self.stage = 'release'
            self.release_tick = e._tick
            yield from self.hold(3, [1., -1.])
            yield from self.hold(self.REST_ACTIONS, [1., -1.])
        self.done = True

"""NeedlePickCentre: pick a needle by its BLUNT end, carry it to the camera-frame centre, sharp tip up.

New variant (the stock NeedlePick and NeedlePickContact are untouched). Differences:
  * no goal marker. The goal is a 3D point on the optical axis of the fixed rollout camera at a
    set height above the mat; success is checked in camera pixels, not against a drawn target.
  * the needle starts either FLAT (arc plane on the mat) or ARCHED (arc plane vertical, standing on
    both tips, apex 20 mm SI up) - the `pose` task parameter, 'random' draws it from the seed.
  * the oracle grasps the blunt end (never the sharp end), lifts, then rotates the wrist during the
    lift so the needle hangs from the blunt end as a U with the sharp tip pointing up, plane facing the
    camera, and carries it to the image centre. Frozen jaw-needle pose (bounded weld) holds it.
  * orientation of the tool is commanded in full (IK on tool_roll/pitch/yaw); the stock action is
    kept (dx, dy, dz, ., jaw) and the oracle sets `env.rot_goal`, which the env slews at <= ROT_RATE per step.
Units: simulator units, SCALING=5 (SI = sim/5). Needle frame N: URDF frame of needle_40mm (arc centre
at origin, arc midpoint at -x, blunt end (0,+R), sharp tip (0,-R), tip direction +x).
"""
import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from surgical_sim.assets import asset_path
from vantage.tasks.needle_pick_contact import NeedlePickContact, JAW_LEN
from vantage.rendering import presentation as look

R_ARC = .1                    # wire centre-line radius, sim (20 mm SI)
GRASP_DEG = 16.               # grasp point is this far (arc angle, 5.6 mm SI) inboard of the blunt end
BLUNT_DEG = 90.               # blunt end at arc angle 90 deg in N, sharp tip at 270
COM_HEIGHT = .22              # target needle-COM height above the pad, sim (44 mm SI)
IMG_W, IMG_H = 848, 480
ROT_RATE = np.deg2rad(10.)    # wrist orientation slew limit per action step
# success thresholds
MIN_COM_H = .18               # COM >= 36 mm SI above the pad
MIN_LOW_H = .10               # lowest needle point >= 20 mm SI above the pad
MAX_PIXEL = 25.               # |COM projection - image centre| <= 25 px (848x480, 3% of the width)
MAX_TIP_UP_DEG = 15.          # angle(tip direction, world up) <= 15 deg
HOLD_STEPS = 4
CAMERA_ELEV = np.deg2rad(38.)   # rollout camera elevation; Presentation 45 deg floor is lowered to this
_MESH = None


def needle_mesh():
    global _MESH
    if _MESH is None:
        p = asset_path('needle/meshes/needle_40mm.obj')
        _MESH = np.array([[float(x) for x in l.split()[1:4]] for l in open(p) if l.startswith('v ')]) * 5.
    return _MESH


def centre_ok(held, com_h, low_h, px_err, tip_up_deg):
    """One step of the NeedlePickCentre predicate (pure): held, lifted, centred in the camera image and tip up."""
    return bool(held and com_h >= MIN_COM_H and low_h >= MIN_LOW_H and px_err <= MAX_PIXEL and tip_up_deg <= MAX_TIP_UP_DEG)


def hold_count(hold, ok):
    """Consecutive-step counter shared by the hold-based predicates: reset on a failing step."""
    return hold + 1 if ok else 0


def arc_point(theta_deg):
    t = np.deg2rad(theta_deg)
    return np.array([R_ARC * np.cos(t), R_ARC * np.sin(t), 0.])


class NeedlePickCentre(NeedlePickContact):
    def __init__(self, seed=None, pose='random', **kw):
        if pose not in ('flat', 'arched', 'random'):raise ValueError(pose)
        self.pose_param = pose
        self.pose = None
        self.rot_goal = None
        self.trace = []
        self.bearing = np.array([1., 0., 0.])   # horizontal direction away from the camera
        super().__init__(seed=seed, max_episode_steps=kw.pop('max_episode_steps', 90), **kw)

    # ---- initial pose (seeded) ----
    def _sample_object_pose(self):
        pose = self.pose_param
        if pose == 'random':pose = 'flat' if self.rng.rand() < .5 else 'arched'
        self.pose = pose
        w = self.workspace_limits1
        p0 = np.array([w[0].mean() + (self.rng.rand() - .5) * .1, w[1].mean() + (self.rng.rand() - .5) * .1, w[2, 0] + .01])
        if pose == 'flat':
            # chord axis within +-20 deg of the image horizontal (arc opens toward / away from the camera), blunt end on either side:
            # then a flat arc is always a wide shallow arc in the image, which separates it from the tall arched one
            yaw = np.deg2rad(self.rng.uniform(-20, 20)) + (np.pi if self.rng.rand() < .5 else 0.)
            rot = Rotation.from_euler('z', yaw)
        else:   # plane normal azimuth in [-62,-42] deg (mod 180) from the camera bearing: the horizontal jaw axis must lie in the arm's reachable azimuth band; blunt leg on either side
            phi = np.deg2rad(self.rng.uniform(-62, -42)) + (np.pi if self.rng.rand() < .5 else 0.)
            rot = Rotation.from_euler('z', phi) * Rotation.from_euler('y', 90, degrees=True)
        return p0, rot.as_quat()

    # ---- needle / camera geometry ----
    def needle_state(self):
        q = self.robot.state.body_q.numpy()
        wp = q[self.needle_bodies['waypoint_0']]
        Rn = Rotation.from_quat(wp[3:]); C = wp[:3].astype(float)
        b = q[self.needle_bodies['baseLink']]
        com = b[:3] + Rotation.from_quat(b[3:]).apply(self.robot.model.body_com.numpy()[self.needle_bodies['baseLink']])
        return SimpleNamespace(C=C, Rn=Rn, com=com.astype(float), verts=C + Rn.apply(needle_mesh()),
                               tip=C + Rn.apply([0, -R_ARC, 0]), tip_dir=Rn.apply([1., 0, 0]))

    def camera(self):
        return self._cam

    def _build_camera(self):
        intr = SimpleNamespace(tan_v=np.tan(np.deg2rad(22.5)), aspect=IMG_W / IMG_H)
        direction = np.array([-np.cos(CAMERA_ELEV), 0., np.sin(CAMERA_ELEV)])
        c = self.workspace_limits1[:2].mean(1)
        g = np.array([c[0], c[1], self.pad_top + COM_HEIGHT])
        for _ in range(60):   # the goal lies on the optical axis of the camera that is fitted around it: iterate to the fixed point
            pts = self.framing_points(g)
            eye, target = look.fit_camera(pts, direction, intr, .18)
            f = (target - eye) / np.linalg.norm(target - eye)
            g2 = eye + f * ((g[2] - eye[2]) / f[2])
            done = np.linalg.norm(g2 - g) < 1e-9
            g = g2
            if done:break
        self._cam = dict(eye=eye, target=target, rot=look.look_at_world(eye, target), intr=intr, forward=f, points=pts)
        return g

    def framing_points(self, g):
        c = self.workspace_limits1[:2].mean(1); z = self.pad_top
        sp = [[c[0] + sx, c[1] + sy, z] for sx in (-.15, .15) for sy in (-.15, .15)]   # needle spawn area incl. arc extent
        gb = [[g[0] + sx, g[1] + sy, g[2] + sz] for sx in (-.05, .05) for sy in (-.12, .12) for sz in (-.12, .12)]
        sw = [[g[0] + sx, g[1] + sy, g[2] + sz] for sx in (-.1, .1) for sy in (-.2, .2) for sz in (.0, .2)]   # needle swing while the wrist turns
        start = [self._initial_position()]
        return np.array(sp + gb + sw + start, float)

    def to_pixels(self, pts):
        cam = self._cam
        ndc, depth = look.project(np.atleast_2d(pts), cam['eye'], cam['rot'], cam['intr'])
        return np.stack([(ndc[:, 0] + 1) / 2 * IMG_W, (1 - ndc[:, 1]) / 2 * IMG_H], -1), depth

    # ---- reset / goal ----
    def reset(self, seed=None):
        obs = super().reset(seed)
        self.goal = self._build_camera()
        self._hold = 0; self.trace = []; self._last = None
        from vantage.oracles.needle_pick_centre import CentreOracle
        self.oracle = CentreOracle(self)
        self.rot_goal = Rotation.from_quat(self.robot.link_pose('psm_tool_yaw_link')[3:])
        return self._get_obs()

    def _sample_goal(self):
        return self._waypoint_pose()[:3]   # placeholder until reset() builds the camera-frame goal

    # ---- control ----
    def _action_target(self, eef, action):
        a = np.clip(action, -1, 1)
        lo = np.array([2.2, -.6, 3.30]); hi = np.array([3.3, .6, 3.95])
        pos = np.clip(eef[:3] + a[:3] * .05, lo, hi)
        cur = Rotation.from_quat(eef[3:])
        goal = self.rot_goal if self.rot_goal is not None else cur
        err = (goal * cur.inv()).as_rotvec(); ang = np.linalg.norm(err)
        step = cur if ang < 1e-9 else Rotation.from_rotvec(err * min(1., ROT_RATE / ang)) * cur
        return pos, step.as_euler('xyz'), 0. if a[4] < 0 else np.deg2rad(40)

    def get_oracle_action(self, obs):
        return self.oracle.act(obs)

    # ---- success: camera-frame centre, lifted, tip up, held ----
    def metrics(self):
        n = self.needle_state()
        px, depth = self.to_pixels(n.com)
        up = float(np.degrees(np.arccos(np.clip(n.tip_dir[2], -1, 1))))
        jaw = self.robot.link_pose('psm_tool_tip_link')[:3]
        away = n.tip - jaw     # tip relative to jaws
        toward = jaw - n.tip   # tip -> jaws
        away_deg = float(np.degrees(np.arccos(np.clip(n.tip_dir @ toward / np.linalg.norm(toward), -1, 1))))
        m = dict(com_h=float(n.com[2] - self.pad_top), low_h=float(n.verts[:, 2].min() - self.pad_top),
                 px_err=float(np.linalg.norm(px[0] - [IMG_W / 2, IMG_H / 2])), tip_up_deg=up,
                 tip_vs_toward_jaw_deg=away_deg, held=bool(self._activated >= 0), com_px=px[0].tolist())
        m['ok'] = centre_ok(m['held'], m['com_h'], m['low_h'], m['px_err'], up)
        return m

    def _is_success(self, achieved, desired):
        m = self.metrics(); self._last = m
        self._hold = hold_count(self._hold, m['ok'])
        return float(self._hold >= HOLD_STEPS)

    def step(self, action):
        obs, r, done, info = super().step(action)
        m = self._last
        m['phase'] = self.oracle.phase; m['step'] = self.elapsed_steps
        self.trace.append(m); info['metrics'] = m
        return obs, r, done, info

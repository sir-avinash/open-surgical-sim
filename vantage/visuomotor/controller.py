"""Visual servo state machine for NeedleRings.

Narrow interface: `Controller(cameras).step(observation) -> command`.
  observation = {'eef': two [x,y,z,qx,qy,qz,qw] tool-yaw-link poses (right, left),
                 'jaw': two jaw opening angles (rad), 'images': [left_rgb, right_rgb] or None}
  command     = {'action': 10-vector (only the jaw entries 4 and 9 are non-zero), 'pose': {arm: (position, quat)},
                 'want_images': bool, 'stage': str, 'status': 'running'|'done'|'failed', ...}
Arm 0 is the right PSM, arm 1 the left PSM.
"""
import time
import numpy as np
from scipy.spatial.transform import Rotation

from . import perception as V
from . import priors as P
from .tracking import HeldNeedle

# ---- tool-design constants. Provenance: vantage/tasks/needle_rings_regrasp_v3.py unless stated.
H_OFFSET = np.radians(-12.7)      # insertion direction vs ring axis, about +z (v3 NU=20 deg re-expressed in the ring frame)
TAU = np.radians(-40.)            # tilt of the needle's circle plane about the insertion direction (v3 TAU)
TH0, TH1, TH2 = np.radians(-125.), np.radians(60.5), np.radians(115.)   # tip angle: start, insertion end, pull end
A_PICK, A_LEFT, A_RIGHT = 88., 33., 88.   # grasp arc parameters (v1 A1, v3 A_LEFT / A_RIGHT)
D_LEFT = (50., 60.)               # left jaw axis in the needle frame: polar / azimuth, deg
D_RIGHT2 = (25., 330.)            # right regrasp jaw axis
GRIP_ADV = .008                   # jaw tip passes the wire by this much
PICK_DEPTH = .002                 # pick: jaw tip this far below the wire centre (v1)
STANDOFF = .05                    # pre-grasp distance along the jaw axis
PICK_ABOVE = .05                  # height above the wire before descending (v1)
TRAVEL_ABOVE_RING = .045          # travel height above the ring top (v1)
LIFT_CLEAR = .06                  # needle height above the ring centre after the pick (v1 CLEAR)
TRANSIT_ABOVE_RING = .134         # transit height of the arc centre above the ring centre (v3 zc)
LIFT_PRESENT = .085
UPRIGHT_P = np.array([2.80, -.07, 3.76])   # presentation point, robot frame: a free-space pose chosen for joint limits (v3)
UPRIGHT_PHI = np.radians(90.)              # presented needle plane heading, robot frame (v3)
# Receiver transit via-points for rings on the left tool's side (v3 VIA, added with the target-ring option), selected
# from the PERCEIVED ring centre. These are collision-avoidance constants tuned to this ring layout.
LEFT_SIDE_Y = -.1                          # ring centre y below this: on the left tool's side
FAR_ROW_X = 2.8                            # ...and x above this: in the far row
VIA_LEFT_BACKOFF = .10                     # left tool: first go this far behind its pre-grasp along the jaw axis
VIA_RIGHT_OFFSET = np.array([-.1183, .0264, -.1052])   # right tool, left-side far-row ring: offset from its pre-grasp
WITHDRAW_RIGHT, WITHDRAW_LEFT = .10, .08
SWEEP_STEP = np.radians(5.)

# ---- servo / verification constants (this program's own)
TOL_P, TOL_R = .004, np.radians(4.)   # tool tracking gate before the next target (v3 _run)
JAW_HOLDING = .015                # jaws commanded closed but stopped wider than this (rad) have something between them
                                  # (v1 used .04 and rejected true holds that read .031-.037; empty jaws read .000)
PRESENT_MIN = .8                  # perception.presence at the estimated pose (true >= .91, 0.02-offset <= .73 on S2 recordings)
JAW_WIRE_MAX = .008               # estimated wire must pass this close to the receiver's grasp point before the giver opens
TIP_UP_AIM_DEG = 4.               # keep re-aiming above this (v3 final loop)
PICK_RETRIES = 2
CLOSE_RETRIES = 2


class Failure(Exception):
    pass


def _interp(p0, r0, p1, r1, dp, dr=np.radians(6.)):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    rv = (r1 * r0.inv()).as_rotvec()
    n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / dp, np.linalg.norm(rv) / dr))))
    return [(p0 + (p1 - p0) * k / n, Rotation.from_rotvec(rv * k / n) * r0) for k in range(1, n + 1)]


def _frame(g, d):
    g = g / np.linalg.norm(g)
    return Rotation.from_matrix(np.stack([g, d, np.cross(g, d)], 1))


def _grasp_pose(c, R, a, dpol):
    """Jaw-tip grasp point, jaw axis and yaw-link orientation for a grasp at arc parameter a (needle at c, R)."""
    pol, az = np.radians(dpol)
    radial = P.arc_local(a) / P.NEEDLE_R
    tangent = P.arc_tangent_local(a)
    d_local = np.cos(pol) * np.array([0, 0, -1.]) + np.sin(pol) * (np.cos(az) * radial + np.sin(az) * tangent)
    d = R.apply(d_local)
    return c + R.apply(P.arc_local(a)), d, _frame(np.cross(R.apply(tangent), d), d)


def _needle_rot(theta, h, w, n):
    tx = theta - 1.5 * np.pi
    return Rotation.from_matrix(np.stack([np.cos(tx) * h + np.sin(tx) * w, -np.sin(tx) * h + np.cos(tx) * w, -n], 1))


def passage(ring_c, ring_a, c, R, min_side=.012):
    """Does the (estimated) wire cross the ring plane inside the opening, with wire on both sides?"""
    a = np.linspace(-90, 90, 361)
    pts = V.arc_world(c, R, a)
    s = (pts - ring_c) @ ring_a
    for i in range(len(s) - 1):
        if s[i] * s[i + 1] < 0:
            rho = np.linalg.norm(pts[i] - ring_c - s[i] * ring_a)
            side = np.radians(a[i] + 90.) * P.NEEDLE_R
            if rho + P.NEEDLE_WIRE_R < P.RING_HOLE_R and min(side, np.pi * P.NEEDLE_R - side) >= min_side:
                return True, float(rho)
    return False, None


class Controller:
    def __init__(self, cameras, *, inject_pick_offset=0.):
        self.cams = cameras
        self.inject_pick_offset = float(inject_pick_offset)   # fault injection for the S3 missed-pick test
        self.obs = None
        self.targets = [None, None]
        self.jaw_cmd = [1., 1.]
        self.stage = 'start'
        self.want = True
        self.status = 'running'
        self.reason = None
        self.ball = self.ring = self.needle = None
        self.held = None
        self.log = []             # visual measurements and gate decisions, in order
        self.timing = []          # seconds per perception call
        self.C = self.hwn = None
        self.retries = {'pick': 0, 'left_close': 0, 'right_close': 0}
        self._gen = None
        self.t = 0

    # ------------------------------------------------------------ interface
    def step(self, observation):
        self.t += 1
        self.obs = observation
        if self._gen is None:
            for arm in (0, 1):
                e = observation['eef'][arm]
                self.targets[arm] = (np.array(e[:3], float), Rotation.from_quat(e[3:]))
            self._gen = self._program()
        if self.status == 'running':
            try:
                next(self._gen)
            except StopIteration:
                self.status = 'done'
            except Failure as exc:
                self.status, self.reason, self.want = 'failed', f'{self.stage}: {exc}', False
        return self._command()

    def _command(self):
        action = np.zeros(10)
        action[4], action[9] = self.jaw_cmd
        needle = None
        if self.held is not None:
            c, R = self.held.pose(self.obs['eef'][self.held.arm])
            needle = (c, R.as_quat())
        elif self.needle is not None:
            needle = (self.needle[0], self.needle[1].as_quat())
        return {'action': action, 'pose': {i: (p.copy(), r.as_quat()) for i, (p, r) in enumerate(self.targets)},
                'want_images': self.want, 'stage': self.stage, 'status': self.status, 'reason': self.reason,
                'overlay': {'ball': self.ball, 'ring': None if self.ring is None else (self.ring['c'], self.ring['a']),
                            'needle': needle, 'arc_centre': self.C, 'plane': self.hwn},
                'retries': dict(self.retries)}

    # ------------------------------------------------------------ primitives (generators; one yield = one env step)
    def _note(self, kind, **values):
        self.log.append({'t': self.t, 'stage': self.stage, 'kind': kind, **values})

    def _wait(self, steps):
        for _ in range(steps):
            yield

    def _images(self):
        """Request a fresh stereo pair at the current (held) targets."""
        self.want = True
        yield
        self.want = False
        if self.obs['images'] is None:
            raise Failure('no images delivered')
        return self.obs['images']

    def _move(self, arm, path, *, tol_p=TOL_P, tol_r=TOL_R, timeout=60):
        for p, r in path:
            self.targets[arm] = (p, r)
            for _ in range(timeout):
                yield
                e = self.obs['eef'][arm]
                if np.linalg.norm(e[:3] - p) < tol_p and (Rotation.from_quat(e[3:]).inv() * r).magnitude() < tol_r:
                    break

    def _pose(self, arm):
        e = self.obs['eef'][arm]
        return np.array(e[:3], float), Rotation.from_quat(e[3:])

    def _look(self, label):
        images = yield from self._images()
        t = time.perf_counter()
        st = self.held.look(images, self.obs['eef'], self.obs['jaw'])
        self.timing.append(('track', time.perf_counter() - t))
        c, R = self.held.pose(self.obs['eef'][self.held.arm])
        self._note('look', label=label, presence=st['presence'], coverage=st['coverage'], n_matched=st['n_matched'], c=c, q=R.as_quat(), arm=self.held.arm)
        return st

    def _needle_now(self):
        return self.held.pose(self.obs['eef'][self.held.arm])

    def _eef_for(self, c, R):
        """Yaw-link pose that puts the held needle at (c, R)."""
        p, Rrel = self.held.rel
        Re = R * Rrel.inv()
        return c - Re.apply(p), Re

    def _needle_path(self, poses, dp=.015, dr=np.radians(5.)):
        out = []
        for (p0, r0), (p1, r1) in zip(poses[:-1], poses[1:]):
            out += [self._eef_for(p, r) for p, r in _interp(p0, r0, p1, r1, dp, dr)]
        return out

    # ------------------------------------------------------------ stages
    def _program(self):
        yield from self._perceive_scene()
        yield from self._pick()
        yield from self._insert()
        yield from self._handover_left()
        yield from self._pull()
        yield from self._present()
        yield from self._handover_right()
        yield from self._final()

    def _detect_needle(self):
        for _ in range(3):
            images = yield from self._images()
            t = time.perf_counter()
            fit = V.detect_needle(images, self.cams, self.obs['eef'], self.obs['jaw'])
            self.timing.append(('detect_needle', time.perf_counter() - t))
            if fit is not None:
                self.needle = (fit['c'], fit['R'])
                self._note('needle', c=fit['c'], q=fit['R'].as_quat(), coverage=fit['coverage'], end_margin=fit['end_margin'])
                return
        raise Failure('needle not found')

    def _perceive_scene(self):
        self.stage = 'look'
        for _ in range(3):
            images = yield from self._images()
            t = time.perf_counter()
            self.ball = V.detect_ball(images, self.cams)
            ring = None if self.ball is None else V.detect_rings(images, self.cams, self.ball[:2])
            self.timing.append(('detect_target', time.perf_counter() - t))
            if ring is not None and ring['ball_offset'] < .05:
                break
        else:
            raise Failure('target ring not found above the red ball')
        a = ring['a'] * np.array([1., 1., 0.])           # rings stand upright: use the horizontal axis
        a /= np.linalg.norm(a)
        if a[1] > 0:                                      # insertion sense: from the right tool's side to the left's
            a = -a
        ring['a'] = a
        self.ring = ring
        h = Rotation.from_euler('z', H_OFFSET).apply(a)
        tilt = Rotation.from_rotvec(h * TAU)
        w = tilt.apply([0, 0, 1.])
        n = tilt.apply(np.cross([0, 0, 1.], h))
        self.hwn = (h, w, n)
        self.C = ring['c'] + P.NEEDLE_R * w
        self._note('ring', c=ring['c'], a=a, ball=self.ball, rms_px=ring['rms_px'])
        yield from self._detect_needle()

    def _pick(self):
        rc = self.ring['c']
        down = np.array([0, 0, -1.])
        while True:
            self.stage = 'approach'
            self.jaw_cmd[0] = 1.
            c, R = self.needle
            G = c + R.apply(P.arc_local(A_PICK))
            radial = (G - c) * np.array([1., 1., 0.])
            p0, r0 = self._pose(0)
            if radial @ r0.apply([1., 0, 0]) < 0:
                radial = -radial
            r1 = _frame(radial, down)
            tip = G + PICK_DEPTH * down
            if self.retries['pick'] == 0 and self.inject_pick_offset:
                tip = tip + self.inject_pick_offset * radial / np.linalg.norm(radial)
            high = max(rc[2] + P.RING_OUTER_R + TRAVEL_ABOVE_RING, tip[2] + PICK_ABOVE)
            eef = lambda t: t - P.JAW_LENGTH * down
            over = np.array([tip[0], tip[1], high])
            yield from self._move(0, _interp(p0, r0, eef(over), r1, .025))
            above = np.array([tip[0], tip[1], G[2] + PICK_ABOVE])
            yield from self._move(0, _interp(eef(over), r1, eef(above), r1, .025))
            self.stage = 'descend'
            yield from self._move(0, _interp(eef(above), r1, eef(tip), r1, .015), tol_p=.003)
            self.stage = 'close'
            self.jaw_cmd[0] = -1.
            yield from self._wait(6)
            at_close = np.array(self.obs['eef'][0], float)
            self.held = HeldNeedle(self.cams, 0, at_close, c, R)
            self.stage = 'verify_grasp'
            lift = max(rc[2] + LIFT_CLEAR - G[2], .06)
            p1, r1m = self._pose(0)
            yield from self._move(0, _interp(p1, r1m, p1 + [0, 0, lift], r1m, .025))
            images = yield from self._images()
            masks = V.needle_masks(images, self.cams, self.obs['eef'], self.obs['jaw'])
            left_behind = V.presence(V.make_views(masks, self.cams), c, R)[0]
            st = self.held.look(images, self.obs['eef'], self.obs['jaw'])
            jaw = self.obs['jaw'][0]
            took = bool(jaw > JAW_HOLDING and st['presence'] >= PRESENT_MIN and left_behind < .3)
            nc, nR = self._needle_now()
            self._note('gate_grasp', passed=took, jaw=jaw, held_presence=st['presence'], left_behind_presence=left_behind, c=nc, q=nR.as_quat(), arm=0)
            if took:
                return
            self.retries['pick'] += 1
            self.held = None
            if self.retries['pick'] > PICK_RETRIES:
                raise Failure('grasp did not take')
            self.jaw_cmd[0] = 1.
            self.stage = 'regrasp'
            p, r = self._pose(0)
            yield from self._move(0, _interp(p, r, p + [0, 0, .06], r, .025))
            yield from self._detect_needle()

    def _insert(self):
        rc = self.ring['c']
        h, w, n = self.hwn
        C = self.C
        zc = rc[2] + TRANSIT_ABOVE_RING
        R0 = _needle_rot(TH0, h, w, n)
        self.stage = 'to_start'
        nc, Rn = self._needle_now()
        legs = [np.array([nc[0], nc[1], zc]), np.array([C[0], C[1], zc]), C + [0, 0, .06], C]
        rots = [Rn, R0, R0, R0]
        for i, (target, rot) in enumerate(zip(legs, rots)):
            nc, Rn = self._needle_now()
            yield from self._move(0, self._needle_path([(nc, Rn), (target, rot)]))
            if i < 3:
                yield from self._look(f'transit{i}')
                if i == 2:                      # re-place the needle with the updated estimate before the last descent
                    yield from self._move(0, [self._eef_for(target, rot)])
        self.stage = 'sweep'
        yield from self._move(0, [self._eef_for(C, _needle_rot(th, h, w, n)) for th in np.arange(TH0, TH1 + 1e-9, SWEEP_STEP)])
        self.stage = 'verify_threaded'
        images = yield from self._images()
        c, R = self._needle_now()
        masks = V.needle_masks(images, self.cams, self.obs['eef'], self.obs['jaw'])
        seen = V.presence(V.make_views(masks, self.cams), c, R)[0]
        ok, rho = passage(rc, self.ring['a'], c, R)
        ok = bool(ok and seen >= PRESENT_MIN and self.obs['jaw'][0] > JAW_HOLDING)
        self._note('gate_threaded', passed=ok, rho=rho, presence=seen, c=c, q=R.as_quat(), arm=0)
        if not ok:
            raise Failure('needle not verified through the ring')

    def _receive(self, arm, a, dpol, counter, label):
        """Approach and close the receiving tool on the needle held by the other tool; verify before returning."""
        other = 1 - arm
        self.stage = f'{label}_approach'
        self.jaw_cmd[arm] = 1.
        c, R = self._needle_now()
        G, d, Re = _grasp_pose(c, R, a, dpol)
        p, r = self._pose(arm)
        pre = G - d * (STANDOFF + P.JAW_LENGTH)
        path = []
        rc = self.ring['c']
        if rc[1] < LEFT_SIDE_Y and (arm == 1 or rc[0] > FAR_ROW_X):
            via = pre - d * VIA_LEFT_BACKOFF if arm == 1 else pre + VIA_RIGHT_OFFSET
            path = _interp(p, r, via, Re, .02)
            p, r = via, Re
        yield from self._move(arm, path + _interp(p, r, pre, Re, .02), tol_p=.006, timeout=40)
        while True:
            self.stage = f'{label}_advance'
            yield from self._look(f'{label}_standoff')     # the compliant grip lets the needle move: re-observe first
            c, R = self._needle_now()
            G, d, Re = _grasp_pose(c, R, a, dpol)
            p, r = self._pose(arm)
            yield from self._move(arm, _interp(p, r, G + d * (GRIP_ADV - P.JAW_LENGTH), Re, .01), timeout=40)
            self.stage = f'{label}_close'
            self.jaw_cmd[arm] = -1.
            yield from self._wait(8)
            images = yield from self._images()
            c, R = self._needle_now()
            tip = self.obs['eef'][arm][:3] + Rotation.from_quat(self.obs['eef'][arm][3:]).apply([0, P.JAW_LENGTH, 0])
            axis = Rotation.from_quat(self.obs['eef'][arm][3:]).apply([0, 1., 0])
            arc = V.arc_world(c, R, np.linspace(-90, 90, 361))
            dist = float(np.linalg.norm(arc - (tip - GRIP_ADV * axis), axis=1).min())
            masks = V.needle_masks(images, self.cams, self.obs['eef'], self.obs['jaw'])
            seen = V.presence(V.make_views(masks, self.cams), c, R)[0]
            jaw = self.obs['jaw'][arm]
            ok = bool(jaw > JAW_HOLDING and dist < JAW_WIRE_MAX and seen >= PRESENT_MIN)
            self._note(f'gate_{label}', passed=ok, jaw=jaw, wire_to_jaw=dist, presence=seen, c=c, q=R.as_quat(), arm=other)
            if ok:
                return c, R
            self.retries[counter] += 1
            if self.retries[counter] > CLOSE_RETRIES:
                raise Failure('receiving jaws did not verify; giver keeps the needle')
            self.jaw_cmd[arm] = 1.
            yield from self._wait(3)
            p, r = self._pose(arm)
            yield from self._move(arm, [(p - axis * .02, r)])

    def _release(self, giver, receiver_eef_needle, distance):
        """Open the giver, back it off along its jaw axis, and hand the estimate to the receiving tool."""
        self.stage = 'release'
        c, R = receiver_eef_needle
        receiver = 1 - giver
        self.held = HeldNeedle(self.cams, receiver, self.obs['eef'][receiver], c, R, sigma_pos=.004, sigma_rot=np.radians(5.))
        self.jaw_cmd[giver] = 1.
        yield from self._wait(5)
        p, r = self._pose(giver)
        yield from self._move(giver, _interp(p, r, p - r.apply([0, 1., 0]) * distance, r, .02))

    def _handover_left(self):
        c, R = yield from self._receive(1, A_LEFT, D_LEFT, 'left_close', 'left')
        yield from self._release(0, (c, R), WITHDRAW_RIGHT)
        st = yield from self._look('after_release_left')
        if st['presence'] < PRESENT_MIN:
            raise Failure('needle not with the left tool after release')

    def _pull(self):
        self.stage = 'pull'
        h, w, n = self.hwn
        yield from self._move(1, [self._eef_for(self.C, _needle_rot(th, h, w, n)) for th in np.arange(TH1, TH2 + 1e-9, SWEEP_STEP)])
        self.stage = 'verify_pulled'
        st = yield from self._look('pull_end')
        c, R = self._needle_now()
        a = self.ring['a']
        through, _ = passage(self.ring['c'], a, c, R)
        blunt = float((V.arc_world(c, R, 90.) - self.ring['c']) @ a)
        ok = bool(not through and blunt > .004 and st['presence'] >= PRESENT_MIN and self.obs['jaw'][1] > JAW_HOLDING)
        self._note('gate_pulled', passed=ok, blunt_beyond=blunt, presence=st['presence'], c=c, q=R.as_quat(), arm=1)
        if not ok:
            raise Failure('blunt end not verified out of the ring')

    def _present(self):
        self.stage = 'present'
        h, w, n = self.hwn
        R2 = _needle_rot(TH2, h, w, n)
        yield from self._move(1, [self._eef_for(self.C + [0, 0, z], R2) for z in np.linspace(.02, LIFT_PRESENT, 5)])
        self.stage = 'upright'
        x = np.array([np.cos(UPRIGHT_PHI), np.sin(UPRIGHT_PHI), 0.])
        y = np.array([0., 0., -1.])
        Rf = Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], 1))
        target = UPRIGHT_P
        c0, R0 = self.C + [0, 0, LIFT_PRESENT], R2
        half = (c0 + (target - c0) * .5, Rotation.from_rotvec((Rf * R0.inv()).as_rotvec() * .5) * R0)
        yield from self._move(1, self._needle_path([(c0, R0), half], dp=.012), tol_r=np.radians(6.))
        yield from self._look('upright_half')
        c, R = self._needle_now()
        yield from self._move(1, self._needle_path([(c, R), (target, Rf)], dp=.012), tol_r=np.radians(6.))
        yield from self._look('upright_end')

    def _handover_right(self):
        c, R = yield from self._receive(0, A_RIGHT, D_RIGHT2, 'right_close', 'right')
        yield from self._release(1, (c, R), WITHDRAW_LEFT)

    def _final(self):
        self.stage = 'final'
        for i in range(5):
            st = yield from self._look(f'final{i}')
            if st['presence'] < PRESENT_MIN or self.obs['jaw'][0] < JAW_HOLDING:
                raise Failure('needle not with the right tool')
            c, R = self._needle_now()
            chord = R.apply(P.arc_local(-90.) - P.arc_local(90.)) / (2 * P.NEEDLE_R)
            up = float(np.degrees(np.arccos(np.clip(chord[2], -1, 1))))
            self._note('gate_tip_up', passed=bool(up <= 10.), tip_up_deg=up, presence=st['presence'], c=c, q=R.as_quat(), arm=0)
            if up <= TIP_UP_AIM_DEG or i == 4:
                break
            # rotate about the grasp point until the needle plane is vertical, sharp end up
            G = c + R.apply(P.arc_local(A_RIGHT))
            x = R.apply([1., 0, 0]) * np.array([1., 1., 0.])
            x /= max(np.linalg.norm(x), 1e-9)
            y = np.array([0., 0., -1.])
            Rf = Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], 1))
            rv = (Rf * R.inv()).as_rotvec()
            k = max(1, int(np.ceil(np.linalg.norm(rv) / np.radians(5.))))
            path = []
            for j in range(1, k + 1):
                Rj = Rotation.from_rotvec(rv * j / k) * R
                path.append(self._eef_for(G - Rj.apply(P.arc_local(A_RIGHT)), Rj))
            yield from self._move(0, path, tol_p=.006, tol_r=np.radians(10.), timeout=25)
        if up > 10.:
            raise Failure('tip-up not reached')
        self.stage = 'hold'
        yield from self._wait(12)

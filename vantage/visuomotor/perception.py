"""Classical stereo perception: red ball, target ring, needle arc. RGB images and robot kinematics only."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import priors as P
from .rig import triangulate

# HSV thresholds (OpenCV units), set from the rendering materials: saturated red / blue / yellow parts,
# an unsaturated bright needle, dark (v < 90) tray, table and tool shafts.
RED = lambda h, s, v: ((h <= 8) | (h >= 172)) & (s > 120) & (v > 50)
BLUE = lambda h, s, v: (h >= 85) & (h <= 112) & (s > 100) & (v > 50)
YELLOW = lambda h, s, v: (h >= 20) & (h <= 40) & (s > 120) & (v > 50)
NEEDLE_MAX_SAT = 70
NEEDLE_MIN_VAL = 100


def hsv_channels(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def colour_mask(rgb, rule):
    return rule(*hsv_channels(rgb)).astype(np.uint8)


# ---------------------------------------------------------------- red ball
def detect_ball(images, cams):
    """3D centre of the red marker ball, or None."""
    uvs = []
    for rgb in images:
        m = colour_mask(rgb, RED)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return None
        pts = np.concatenate([c for c in cs if cv2.contourArea(c) > 30] or [max(cs, key=cv2.contourArea)])
        hull = cv2.convexHull(pts)                 # fills the notch cut by the ring's stem
        mom = cv2.moments(hull)
        if mom['m00'] < 100:
            return None
        uvs.append((mom['m10'] / mom['m00'], mom['m01'] / mom['m00']))
    return triangulate(cams, uvs)


# ---------------------------------------------------------------- rings
def _holes(mask):
    cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None:
        return out
    for i, c in enumerate(cs):
        if hier[0][i][3] >= 0 and cv2.contourArea(c) > 80:
            m = cv2.moments(c)
            out.append((np.array([m['m10'] / m['m00'], m['m01'] / m['m00']]), float(cv2.contourArea(c))))
    return out


def _torus_outline(cam, c, n):
    u = np.cross(n, [0., 0., 1.]) if abs(n[2]) < .9 else np.cross(n, [1., 0., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    phi = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rad = np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v
    centre = c + P.RING_R * rad
    surf = (centre[:, None, :] + (P.RING_TUBE_RADIAL * np.cos(th))[None, :, None] * rad[:, None, :]
            + (P.RING_TUBE_AXIAL * np.sin(th))[None, :, None] * n[None, None, :])
    q = cam.project(surf)
    q0 = cam.project(centre)
    t = np.roll(q0, -1, 0) - np.roll(q0, 1, 0)
    m = np.stack([-t[:, 1], t[:, 0]], -1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    m *= np.sign(np.sum((q0 - cam.project(c)) * m, 1))[:, None] + 1e-12
    off = np.sum((q - q0[:, None, :]) * m[:, None, :], -1)
    idx = np.arange(len(phi))
    return np.concatenate([q[idx, off.argmax(1)], q[idx, off.argmin(1)]])


def _axis(az, el):
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def _fit_ring(cams, edges, c0):
    """Fit torus centre and axis to the observed contour pixels of both images."""
    def residual(x, pts):
        out = []
        for cam, e in zip(cams, pts):
            d, _ = cKDTree(_torus_outline(cam, x[:3], _axis(x[3], x[4]))).query(e)
            out.append(np.minimum(d, 6.))
        return np.concatenate(out)
    starts = [np.r_[c0, az, 0.] for az in np.linspace(0, np.pi, 9)[:-1]]
    x = min(starts, key=lambda s: np.mean(residual(s, edges) ** 2))
    pts = edges
    for gate in (5., 3., 2.):
        r = least_squares(residual, x, args=(pts,), loss='soft_l1', f_scale=1., x_scale=[.002] * 3 + [.05] * 2, max_nfev=40)
        x = r.x
        pts = [e[cKDTree(_torus_outline(cam, x[:3], _axis(x[3], x[4]))).query(e)[0] < gate] for cam, e in zip(cams, edges)]
    res = residual(x, pts)
    return x[:3], _axis(x[3], x[4]), float(np.sqrt(np.mean(res ** 2))), min(len(p) for p in pts)


def _heads(mask, rows):
    """Centre of the topmost `rows` pixel rows of every sizeable component: the ring on top of its stem."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 200:
            continue
        v, u = np.nonzero(lab == i)
        head = v < v.min() + rows
        out.append(np.array([(u[head].min() + u[head].max()) / 2., (v[head].min() + v[head].max()) / 2.]))
    return out


def detect_rings(images, cams, near_xy):
    """Ring whose centre lies above `near_xy` (the red ball). Returns dict or None.

    Each ring is found from its see-through hole, matched between the rectified views along image rows,
    then refined by fitting a torus of known size to the colour contours.
    """
    cands = []
    for colour, rule in (('blue', BLUE), ('yellow', YELLOW)):
        masks = [colour_mask(im, rule) for im in images]
        left, right = _holes(masks[0]), _holes(masks[1])
        for uv, area in left:
            disp0 = cams[0].f * np.linalg.norm(cams[1].eye - cams[0].eye) / np.dot(np.array([2.75, 0, 3.55]) - cams[0].eye, cams[0].R[:, 2])
            match = [(abs(uv[0] - w[0] - disp0), w) for w, _ in right if abs(w[1] - uv[1]) < 5 and 0 < uv[0] - w[0] < 2 * disp0]
            if match:
                w = min(match, key=lambda m: m[0])[1]
                cands.append({'colour': colour, 'c': triangulate(cams, [uv, w]), 'uv': [uv, w], 'masks': masks})
    if not any(k['c'][2] > 3.45 and np.linalg.norm(k['c'][:2] - near_xy) < .05 for k in cands):
        # A ring seen nearly edge-on by one camera shows no see-through hole there: propose it from its outline.
        depth = np.dot(np.array([2.75, 0, 3.55]) - cams[0].eye, cams[0].R[:, 2])
        disp0 = cams[0].f * np.linalg.norm(cams[1].eye - cams[0].eye) / depth
        rows = int(2 * cams[0].f * P.RING_OUTER_R / depth)
        for colour, rule in (('blue', BLUE), ('yellow', YELLOW)):
            masks = [colour_mask(im, rule) for im in images]
            right = _heads(masks[1], rows)
            for uv in _heads(masks[0], rows):
                match = [(abs(uv[0] - w[0] - disp0), w) for w in right if abs(w[1] - uv[1]) < 8 and 0 < uv[0] - w[0] < 2 * disp0]
                if match:
                    w = min(match, key=lambda m: m[0])[1]
                    cands.append({'colour': colour, 'c': triangulate(cams, [uv, w]), 'uv': [uv, w], 'masks': masks})
    above = [k for k in cands if k['c'][2] > 3.45]
    if not above:
        return None
    best = min(above, key=lambda k: np.linalg.norm(k['c'][:2] - near_xy))
    edges = []
    for cam, mask, uv in zip(cams, best['masks'], best['uv']):
        radius = cam.f * P.RING_OUTER_R / np.linalg.norm(best['c'] - cam.eye)
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        pts = np.concatenate([c[:, 0] for c in cs]).astype(float)
        edges.append(pts[np.linalg.norm(pts - uv, axis=1) < 1.35 * radius])
    centre, axis, rms, n = _fit_ring(cams, edges, best['c'])
    return {'c': centre, 'a': axis, 'rms_px': rms, 'n_edge': n, 'n_candidates': len(above),
            'ball_offset': float(np.linalg.norm(centre[:2] - near_xy))}


# ---------------------------------------------------------------- tools (self-mask from kinematics)
def tool_mask(cam, eef, jaw):
    """Pixels the robot's own jaws and wrists may cover. eef: [x,y,z,qx,qy,qz,qw] per arm; jaw: opening angle."""
    m = np.zeros((cam.height, cam.width), np.uint8)
    for pose, ang in zip(eef, jaw):
        p = np.asarray(pose[:3], float)
        R = Rotation.from_quat(pose[3:]).as_matrix()
        depth = max(float((p - cam.eye) @ cam.R[:, 2]), .2)
        for s in (-1., 1.):
            d = Rotation.from_rotvec([0, 0, s * max(ang, 0.) / 2]).apply([0, 1., 0])
            a, b = cam.project(np.stack([p, p + P.JAW_LENGTH * (R @ d)]))
            cv2.line(m, tuple(map(int, np.round(a))), tuple(map(int, np.round(b))), 1, int(2 * cam.f * P.JAW_OCCLUDE_R / depth))
        cv2.circle(m, tuple(map(int, np.round(cam.project(p)))), int(cam.f * P.WRIST_OCCLUDE_R / depth), 1, -1)
    return m


def needle_masks(images, cams, eef, jaw):
    out = []
    for rgb, cam in zip(images, cams):
        h, s, v = hsv_channels(rgb)
        metal = ((s < NEEDLE_MAX_SAT) & (v > NEEDLE_MIN_VAL)).astype(np.uint8)
        occ = tool_mask(cam, eef, jaw)
        out.append((metal & (1 - occ), occ, metal))
    return out


# ---------------------------------------------------------------- needle
def arc_world(c, R, a_deg):
    return c + P.arc_local(a_deg) @ R.as_matrix().T


SAMPLE_A = np.arange(-87., 87.1, 3.)


def _measure(cam, mask, occ, c, R, window):
    """For each arc sample: the wire's centre along the image normal of the projected model (sub-pixel), and its width."""
    q = cam.project(arc_world(c, R, SAMPLE_A))
    q1 = cam.project(arc_world(c, R, SAMPLE_A + 1.))
    t = q1 - q
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    m = np.stack([-t[:, 1], t[:, 0]], -1)
    s = np.arange(-window, window + .01, .5)
    grid = (q[:, None, :] + s[None, :, None] * m[:, None, :]).astype(np.float32)
    val = cv2.remap(mask.astype(np.float32), grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)
    z = (arc_world(c, R, SAMPLE_A) - cam.eye) @ cam.R[:, 2]
    w_exp = cam.f * 2 * P.NEEDLE_VISUAL_R / z
    inside = (q[:, 0] > 2) & (q[:, 0] < cam.width - 3) & (q[:, 1] > 2) & (q[:, 1] < cam.height - 3)
    hidden = np.ones(len(q), bool)
    hidden[inside] = occ[q[inside, 1].round().astype(int), q[inside, 0].round().astype(int)] > 0
    offset = np.full(len(q), np.nan)
    width = np.full(len(q), np.nan)
    on = val > .5
    for i in np.where(inside & ~hidden)[0]:
        row = on[i]
        if not row.any():
            continue
        d = np.diff(np.r_[False, row, False].astype(np.int8))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
        mids = (s[starts] + s[ends]) / 2.
        k = int(np.argmin(np.abs(mids)))
        a, b = starts[k], ends[k]
        if a == 0 or b == len(s) - 1:
            continue
        lo = s[a] - .5 * (val[i, a] - .5) / max(val[i, a] - val[i, a - 1], 1e-6)
        hi = s[b] + .5 * (val[i, b] - .5) / max(val[i, b] - val[i, b + 1], 1e-6)
        width[i] = hi - lo
        if .5 * w_exp[i] < hi - lo < 1.7 * w_exp[i]:
            offset[i] = (lo + hi) / 2.
    return q, m, offset, width, ~hidden & inside, w_exp


def _end_angle(cam, mask, occ, c, R, sign):
    """Arc parameter at which the mask stops, walking outward along the model circle from |a| = 65 deg."""
    a = sign * np.arange(65., 112., .5)
    q = cam.project(arc_world(c, R, a)).astype(np.float32)
    if (q[:, 0] < 2).any() or (q[:, 0] > cam.width - 3).any() or (q[:, 1] < 2).any() or (q[:, 1] > cam.height - 3).any():
        return None
    val = cv2.remap(mask.astype(np.float32), q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0]
    hidden = occ[q[:, 1].round().astype(int), q[:, 0].round().astype(int)] > 0
    off = np.where(val <= .5)[0]
    if not len(off) or off[0] == 0:
        return None
    k = off[0]
    if hidden[max(k - 3, 0):k + 3].any():
        return None
    return float(abs(a[k - 1]) + .25)


IDENTITY = Rotation.identity()


def make_views(masks, cams, base=None):
    """One fit view per camera. base = (position, Rotation) of the frame the needle pose is expressed in
    (the holding tool's yaw link while held; the world when None)."""
    p, R = (np.zeros(3), IDENTITY) if base is None else (np.asarray(base[0], float), base[1])
    return [(cam, mask, occ, p, R) for cam, (mask, occ, _) in zip(cams, masks)]


def view_stats(views, c, R):
    n_vis = n_match = 0
    errs = []
    for cam, mask, occ, pb, Rb in views:
        _, _, off, _, vis, _ = _measure(cam, mask, occ, pb + Rb.apply(c), Rb * R, 7.)
        n_vis += int(vis.sum())
        good = np.isfinite(off) & (np.abs(off) < 2.)
        n_match += int(good.sum())
        errs.extend(off[good])
    return {'c': c, 'R': R, 'n_visible': n_vis, 'n_matched': n_match, 'coverage': n_match / max(n_vis, 1),
            'rms_px': float(np.sqrt(np.mean(np.square(errs)))) if errs else 99.}


def presence(views, c, R):
    """Is the wire where the model says it is? Fraction of arc samples, outside the tool self-mask, that project
    onto needle-coloured pixels (2 px tolerance). Unlike `coverage` it does not require an isolated wire of the
    expected width, so it stays meaningful when the needle plane is seen edge-on and the arc overlaps itself.
    Returns (fraction, number of samples tested)."""
    hit = total = 0
    for cam, mask, occ, pb, Rb in views:
        q = cam.project(arc_world(pb + Rb.apply(c), Rb * R, SAMPLE_A)).round().astype(int)
        inside = (q[:, 0] >= 0) & (q[:, 0] < cam.width) & (q[:, 1] >= 0) & (q[:, 1] < cam.height)
        q = q[inside]
        free = occ[q[:, 1], q[:, 0]] == 0
        near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        hit += int((near[q[free, 1], q[free, 0]] > 0).sum())
        total += int(free.sum())
    return hit / max(total, 1), total


def fit_views(views, c0, R0, *, windows=(22., 16., 12., 9., 7., 7.), prior=None, use_ends=True):
    """6-DOF refinement of one arc pose (c, R, expressed in each view's base frame) by edge-based alignment.

    prior = (c, R, sigma_pos, sigma_rot_rad): soft constraint, used while the needle is held.
    """
    c, R = np.asarray(c0, float).copy(), R0
    for window in windows:
        obs = []
        for cam, mask, occ, pb, Rb in views:
            cw, Rw = pb + Rb.apply(c), Rb * R
            q, m, off, _, vis, _ = _measure(cam, mask, occ, cw, Rw, window)
            ok = np.isfinite(off)
            target = q[ok] + off[ok, None] * m[ok]
            ends = []
            if use_ends:
                for sign in (-1., 1.):
                    ae = _end_angle(cam, mask, occ, cw, Rw, sign)
                    if ae is not None and abs(ae - 90.) < 22.:
                        ends.append((sign, cam.project(arc_world(cw, Rw, sign * ae))))
            obs.append((cam, SAMPLE_A[ok], m[ok], target, ends, pb, Rb))
        if sum(len(o[1]) for o in obs) < 8:
            break

        def residual(x):
            Rx = Rotation.from_rotvec(x[3:]) * R
            cx = c + x[:3]
            out = []
            for cam, a, m, target, ends, pb, Rb in obs:
                cw, Rw = pb + Rb.apply(cx), Rb * Rx
                out.append(np.sum((cam.project(arc_world(cw, Rw, a)) - target) * m, 1))
                for sign, uv in ends:                         # along-wire position of the end
                    q = cam.project(arc_world(cw, Rw, np.array([sign * 90., sign * 89.])))
                    t = q[0] - q[1]
                    t /= max(np.linalg.norm(t), 1e-9)
                    out.append(np.array([2. * float((q[0] - uv) @ t)]))
            if prior is not None:
                pc, pR, sp, sr = prior
                out.append((cx - pc) / sp * 2.)
                out.append((Rx * pR.inv()).as_rotvec() / sr * 2.)
            return np.concatenate(out)

        sol = least_squares(residual, np.zeros(6), loss='soft_l1', f_scale=1., x_scale=[.003] * 3 + [.05] * 3, max_nfev=30)
        c = c + sol.x[:3]
        R = Rotation.from_rotvec(sol.x[3:]) * R
    return view_stats(views, c, R)


def fit_needle(masks, cams, c0, R0, **kw):
    return fit_views(make_views(masks, cams), c0, R0, **kw)


def end_widths(masks, cams, c, R):
    """Mean wire width (relative to expectation) within 2-9 deg of each end: (blunt side a>0, sharp side a<0)."""
    out = []
    for sign in (1., -1.):
        a = sign * np.arange(81., 88.1, 1.)
        vals = []
        for cam, (mask, occ, _) in zip(cams, masks):
            q = cam.project(arc_world(c, R, a))
            t = cam.project(arc_world(c, R, a + sign * .5)) - q
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            m = np.stack([-t[:, 1], t[:, 0]], -1)
            s = np.arange(-12., 12.01, .25)
            grid = (q[:, None, :] + s[None, :, None] * m[:, None, :]).astype(np.float32)
            val = cv2.remap(mask.astype(np.float32), grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)
            z = (arc_world(c, R, a) - cam.eye) @ cam.R[:, 2]
            w = (val > .5).sum(1) * .25 / (cam.f * 2 * P.NEEDLE_VISUAL_R / z)
            hidden = occ[np.clip(q[:, 1].round().astype(int), 0, cam.height - 1), np.clip(q[:, 0].round().astype(int), 0, cam.width - 1)] > 0
            vals.extend(w[~hidden])
        out.append(float(np.mean(vals)) if vals else None)
    return out


def orient_ends(masks, cams, fit):
    """Resolve which end is sharp: the arc is symmetric, only the sharp end tapers."""
    plus, minus = end_widths(masks, cams, fit['c'], fit['R'])
    if plus is None or minus is None:
        fit['end_margin'] = 0.
        return fit
    if plus < minus:                                    # sharp end currently at a = +90: flip about the symmetry axis
        fit['R'] = fit['R'] * Rotation.from_euler('x', 180, degrees=True)
        plus, minus = minus, plus
    fit['end_margin'] = float(plus - minus)
    return fit


def _chamfer(dts, cams, c, R):
    a = np.linspace(-90, 90, 46)
    cost = 0.
    for cam, dt in zip(cams, dts):
        q = cam.project(arc_world(c, R, a)).astype(np.float32)
        cost += float(np.mean(cv2.remap(dt, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR, borderValue=50.)))
    return cost


def detect_needle(images, cams, eef, jaw):
    """Find an unheld needle from scratch (no prior pose). Returns fit dict or None.

    Candidates are metal-coloured components of compatible size in both views; each pair is triangulated and
    seeded with 36 in-plane headings of a level arc (an unheld needle rests flat), then refined in 6 DOF.
    """
    masks = needle_masks(images, cams, eef, jaw)
    comps = []
    for mask, _, _ in masks:
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        comps.append([(cent[i], (lab == i)) for i in range(1, n) if 150 < stats[i, cv2.CC_STAT_AREA] < 9000
                      and max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > 25])
    best = None
    for uv0, m0 in comps[0]:
        for uv1, m1 in comps[1]:
            if abs(uv0[1] - uv1[1]) > 12 or not 60 < uv0[0] - uv1[0] < 400:
                continue
            centroid = triangulate(cams, [uv0, uv1])
            dts = [cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) for m in (m0, m1)]
            seeds = []
            for yaw in np.linspace(0, 2 * np.pi, 37)[:-1]:
                R = Rotation.from_euler('z', yaw)
                c = centroid - R.apply([-2 * P.NEEDLE_R / np.pi, 0, 0])
                seeds.append((_chamfer(dts, cams, c, R), c, R))
            seeds.sort(key=lambda s: s[0])
            local = [(mask_pair.astype(np.uint8), occ, metal) for mask_pair, (_, occ, metal) in zip((m0, m1), masks)]
            for _, c, R in seeds[:3]:
                fit = fit_needle(local, cams, c, R)
                score = fit['coverage'] * fit['n_matched'] - 3 * fit['rms_px']
                if best is None or score > best[0]:
                    best = (score, fit, local)
    if best is None or best[1]['coverage'] < .6 or best[1]['n_matched'] < 40:
        return None
    return orient_ends(best[2], cams, best[1])

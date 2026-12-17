"""Fixed-viewpoint sampler for the toy dataset: descriptors, held-out set (farthest point, chosen before generation), fitting and coverage.

A camera is described by (azimuth relative to the task's reference view, elevation, vertical fov, back-off multiplier on the closest distance that keeps
the whole-episode tracked point set inside the frame). The camera is FIXED within an episode; it is fitted to the episode's tracked points (tool tips,
wrists, manipulated objects, soft-body samples), known after the rollout and before rendering (the rollout is one physics pass, the cameras are chosen after it).
"""
import numpy as np
from . import config as C

S = 5.0


def ranges_for(task=None):
    """(lo, hi) arrays of the descriptor region (az_rel, el, vfov, back-off) of a task (`config.CAM_RANGES` with the per-task overrides)."""
    r = dict(C.CAM_RANGES); r.update(C.CAM_RANGES_TASK.get(task, {}) if task else {})
    return np.array([r[k][0] for k in ('az', 'el', 'fov', 'backoff')], float), np.array([r[k][1] for k in ('az', 'el', 'fov', 'backoff')], float)


LO, HI = ranges_for(None)


def to_unit(d, task=None):
    lo, hi = ranges_for(task)
    return (np.asarray(d, float) - lo) / (hi - lo)


def from_unit(u, task=None):
    lo, hi = ranges_for(task)
    return lo + np.asarray(u, float) * (hi - lo)


def heldout_set(task=None):
    """Farthest-point selection of C.HELDOUT_N descriptors from a seeded candidate pool in the unit cube. Deterministic; independent of any rollout.

    The pool lies inside the cube inset by HELDOUT_RADIUS / 2 on every side, so the jitter of a held-out camera never leaves the region and never needs clipping
    (clipping put two held-out cameras of one episode on the same vertical fov bound in an earlier version)."""
    seed = C.HELDOUT_SEED + (0 if task is None else 1000 * (C.TASK_ID[task] + 1))
    rng = np.random.default_rng(seed)
    m = C.HELDOUT_RADIUS / 2
    pool = rng.uniform(m, 1 - m, size=(C.CAND_POOL, 4))
    chosen = [int(np.argmin(np.linalg.norm(pool - 0.5, axis=1)))]   # start from the candidate nearest the centre
    dist = np.linalg.norm(pool - pool[chosen[0]], axis=1)
    for _ in range(C.HELDOUT_N - 1):
        i = int(np.argmax(dist)); chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(pool - pool[i], axis=1))
    return pool[chosen]


def look_at_cv(eye, target):
    """OpenCV camera-to-world rotation (x right, y down, z forward), Z-up world."""
    f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f], axis=1)


def project_cv(points, eye, R_wc, f_px, size=C.IMG):
    """Pixel coordinates (u right, v down, top-left corner origin) and depth of world points; R_wc: camera-to-world (OpenCV)."""
    c = (np.asarray(points, float) - eye) @ R_wc
    z = c[..., 2]
    u = f_px * c[..., 0] / z + size / 2.
    v = f_px * c[..., 1] / z + size / 2.
    return np.stack([u, v], -1), z


def fit_distance(points, direction, tan_v, margin, iters=40):
    """Same fit as presentation.fit_camera (centre in the image plane, then change distance until the extent just fits the margin), square image."""
    from vantage.rendering import presentation as look
    intr = type('I', (), {'tan_v': tan_v, 'aspect': 1.0})()
    return look.fit_camera(points, direction, intr, margin, iters)


def ball_visible_fraction(eye, R_wc, f_px, ball, chain_frames, clear=None):
    """Fraction of the sampled frames in which the target ball (world point `ball`) is inside the image and the eye->ball segment keeps `clear` from every sampled
    arm-chain point of that frame (`chain_frames`: list of (n, 3) arrays). An occlusion proxy: tool shafts and links are thin tubes around the chain."""
    clear = C.BALL_CLEAR if clear is None else clear
    uv, z = project_cv(np.asarray(ball, float)[None], eye, R_wc, f_px)
    inside = bool(z[0] > 0.05 and np.all(np.abs((uv[0] - C.IMG / 2) / (C.IMG / 2)) < C.MAX_NDC_EDGE))
    if not inside:
        return 0.0
    d = np.asarray(ball, float) - eye; L2 = float(d @ d); ok = []
    for P in chain_frames:
        t = np.clip((P - eye) @ d / L2, 0., 1.)
        dist = np.linalg.norm(P - (eye + t[:, None] * d), axis=1)
        ok.append(bool(dist.min() >= clear))
    return float(np.mean(ok)) if ok else 1.0


def make_camera(points, az0_deg, desc, obstacles=None, geom=None, targets=None, needle=None, ball=None):
    """desc = (az_rel, el, vfov, backoff). Returns dict with eye/target (sim units), matrices and coverage numbers, or (None, reason)."""
    az = np.radians(az0_deg + desc[0]); el = np.radians(desc[1]); vfov = np.radians(desc[2])
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    tan_v = np.tan(vfov / 2)
    eye0, target = fit_distance(points, direction, tan_v, C.FIT_MARGIN)
    f_px = C.IMG / 2 / tan_v
    backoff = float(desc[3])
    while True:       # back-off is extended (never reduced) until the eye clears every robot link and all scene geometry; capped at C.CAM_BACKOFF_MAX
        eye = target + backoff * (eye0 - target)
        clr = float(np.linalg.norm(obstacles - eye, axis=1).min()) if obstacles is not None and len(obstacles) else np.inf
        why_geom = geom.blocks(eye, targets) if geom is not None else None
        if (clr >= C.CAM_ROBOT_CLEARANCE and why_geom is None) or backoff >= C.CAM_BACKOFF_MAX:
            break
        backoff += 0.1
    if clr < C.CAM_ROBOT_CLEARANCE:
        return None, f'eye {clr:.2f} from a robot link at max back-off'
    if why_geom is not None:
        return None, f'{why_geom} at max back-off'
    desc = list(desc); desc[3] = backoff
    R = look_at_cv(eye, target)
    uv, z = project_cv(points, eye, R, f_px)
    if (z <= 0.05).any():
        return None, 'behind_camera'
    ndc = (uv - C.IMG / 2) / (C.IMG / 2)
    edge = float(np.abs(ndc).max())
    if edge >= C.MAX_NDC_EDGE:
        return None, f'tracked point at ndc edge {edge:.3f}'
    lo, hi = uv.min(0), uv.max(0)
    box_frac = float(np.prod(np.clip(hi - lo, 0, C.IMG)) / C.IMG ** 2)
    if box_frac < C.MIN_BOX_FRAC:
        return None, f'box fraction {box_frac:.3f}'
    needle_px = None
    if needle is not None:       # projected needle wire width (pixels) at the median camera-to-needle depth over the episode
        depth = float(np.median(((np.asarray(needle, float) - eye) @ R)[:, 2]))
        needle_px = float(f_px * C.NEEDLE_WIRE_SIM / max(depth, 1e-6))
        if needle_px < C.NEEDLE_MIN_PX:
            return None, f'needle wire {needle_px:.2f} px < {C.NEEDLE_MIN_PX}'
    ball_frac = None
    if ball is not None:      # (ball position, per-frame chain points): the red target ball must be in frame and unoccluded in most sampled frames
        ball_frac = ball_visible_fraction(eye, R, f_px, ball[0], ball[1])
        if ball_frac < C.BALL_GEOM_MIN:
            return None, f'target ball visible in {ball_frac:.2f} of the frames'
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = eye
    gnum = (geom.eye_clearance(eye)[0], geom.segment_clearance(eye, targets)[0]) if geom is not None else (None, None)
    return dict(needle_px=needle_px, ball_frac=ball_frac, eye_clear=gnum[0], seg_clear=gnum[1], chain_clear=clr, eye=eye, target=target, R_wc=R, f_px=float(f_px), vfov_deg=float(desc[2]), az_rel=float(desc[0]), el=float(desc[1]), backoff=float(desc[3]),
                dist=float(np.linalg.norm(eye - target)), ndc_edge=edge, box_frac=box_frac, T_wc_sim=T), None


def sample_cameras(points, az0_deg, seed, k=C.K_CAMERAS, n_heldout=C.HELDOUT_SLOTS, max_tries=200, obstacles=None, geom=None, targets=None, needle=None, task=None, ball=None):
    """k fixed cameras for one episode: k - n_heldout from the training region of descriptor space (outside HELDOUT_RADIUS of every held-out point),
    n_heldout drawn within HELDOUT_RADIUS/2 of distinct held-out points. Every rejected candidate is logged with its reason.

    Training slots are stratified: azimuth, elevation and fov are each split into k - n_heldout strata, every slot gets its own stratum on each axis (random permutation per
    axis, per episode), so the spread over the episode does not depend on luck; a slot whose stratum is infeasible falls back to the whole region after C.STRATA_TRIES tries (logged).
    No two cameras of an episode are closer than C.MIN_CAM_UNIT_DIST in the unit descriptor space or C.MIN_CAM_FOV_DEG in fov, so intrinsics and extrinsics are all distinct."""
    rng = np.random.default_rng([C.HELDOUT_SEED, int(seed)])
    H = heldout_set(task); lo, hi = ranges_for(task)
    n_train = k - n_heldout
    perm = [rng.permutation(n_train) for _ in range(3)]
    order = rng.permutation(len(H))
    cams, log, used = [], [], set()

    def distinct(u, desc):
        for c in cams:
            if np.linalg.norm(to_unit([c['az_rel'], c['el'], c['vfov_deg'], c['backoff']], task) - u) < C.MIN_CAM_UNIT_DIST or abs(c['vfov_deg'] - desc[2]) < C.MIN_CAM_FOV_DEG:
                return False
        return True

    for slot in range(k):
        held = slot >= n_train
        for tr in range(max_tries):
            if held:
                free = [j for j in np.roll(order, -(slot - n_train)) if j not in used]      # a held-out point that an accepted camera of this episode already uses is skipped
                j = free[(tr // 12) % len(free)]
                u = H[j] + rng.uniform(-1, 1, 4) * C.HELDOUT_RADIUS / 2      # inside the cube by construction of the held-out pool
            else:
                u = rng.uniform(size=4)
                if tr < C.STRATA_TRIES:
                    for ax in range(3):
                        u[ax] = (perm[ax][slot] + u[ax]) / n_train
                if np.linalg.norm(H - u, axis=1).min() < C.HELDOUT_RADIUS:
                    continue
            desc = from_unit(u, task)
            if not distinct(u, desc):
                continue
            cam, why = make_camera(points, az0_deg, desc, obstacles, geom=geom, targets=targets, needle=needle, ball=ball)
            if cam is not None:
                cam['heldout'] = bool(held); cam['unit'] = u.tolist(); cam['stratum_fallback'] = bool((not held) and tr >= C.STRATA_TRIES); cams.append(cam)
                if held: used.add(int(j))
                break
            log.append(dict(slot=slot, tries=tr, reason=why, desc=desc.tolist()))
        else:
            raise RuntimeError(f'camera slot {slot} found no admissible viewpoint in {max_tries} tries; log={log[-3:]}')
    return cams, log


def resample_camera(points, az0_deg, seed, cams, slot, rnd, task=None, max_tries=300, **geometry):
    """A replacement for camera `slot` of an episode whose rendered view lost the target ball: a fresh descriptor from the same region (a held-out slot is redrawn around its own
    held-out point), outside the held-out radius for a training slot, distinct from the other cameras, accepted by `make_camera` with the same geometry rules. Deterministic from
    (seed, round, slot). Returns the camera dict (with heldout / unit / stratum_fallback set) or None."""
    rng = np.random.default_rng([C.HELDOUT_SEED, int(seed), 7000 + int(rnd), int(slot)])
    H = heldout_set(task); held = bool(cams[slot]['heldout']); others = [c for i, c in enumerate(cams) if i != slot]
    j0 = int(np.argmin(np.linalg.norm(H - np.asarray(cams[slot]['unit']), axis=1))) if held else None
    for tr in range(max_tries):
        if held:
            u = H[j0] + rng.uniform(-1, 1, 4) * C.HELDOUT_RADIUS / 2
        else:
            u = rng.uniform(size=4)
            if np.linalg.norm(H - u, axis=1).min() < C.HELDOUT_RADIUS:
                continue
        desc = from_unit(u, task)
        if any(np.linalg.norm(to_unit([c['az_rel'], c['el'], c['vfov_deg'], c['backoff']], task) - u) < C.MIN_CAM_UNIT_DIST or abs(c['vfov_deg'] - desc[2]) < C.MIN_CAM_FOV_DEG for c in others):
            continue
        cam, why = make_camera(points, az0_deg, desc, **geometry)
        if cam is not None:
            cam['heldout'] = held; cam['unit'] = u.tolist(); cam['stratum_fallback'] = False; cam['resampled_round'] = int(rnd)
            return cam
    return None


def descriptor_row(cam, az0_deg):
    d = cam['eye'] - cam['target']
    az_abs = np.degrees(np.arctan2(d[1], d[0])); el = np.degrees(np.arcsin(d[2] / np.linalg.norm(d)))
    return np.array([az_abs, el, cam['dist'] / S * 1000., cam['vfov_deg'], cam['az_rel'], float(cam['heldout'])], np.float32)


def labels_for(cam):
    """Stored per-camera arrays: intrinsics (3,3) and world-from-camera (4,4) with translation in real mm."""
    K = np.array([[cam['f_px'], 0, C.IMG / 2], [0, cam['f_px'], C.IMG / 2], [0, 0, 1.]])
    T = cam['T_wc_sim'].copy(); T[:3, 3] = T[:3, 3] / S * 1000.
    return K, T

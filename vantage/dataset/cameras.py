"""Fixed-viewpoint sampler for the toy dataset: descriptors, held-out set (farthest point, chosen before generation), fitting and coverage.

A camera is described by (azimuth relative to the task's reference view, elevation, vertical fov, back-off multiplier on the closest distance that keeps
the whole-episode tracked point set inside the frame). The camera is FIXED within an episode; it is fitted to the episode's tracked points (tool tips,
wrists, manipulated objects, soft-body samples), known after the rollout and before rendering (the rollout is one physics pass, the cameras are chosen after it).
"""
import numpy as np
from . import config as C

S = 5.0
LO = np.array([C.CAM_AZ_REL[0], C.CAM_EL[0], C.CAM_VFOV[0], C.CAM_DIST_BACKOFF[0]])
HI = np.array([C.CAM_AZ_REL[1], C.CAM_EL[1], C.CAM_VFOV[1], C.CAM_DIST_BACKOFF[1]])


def to_unit(d):
    return (np.asarray(d, float) - LO) / (HI - LO)


def from_unit(u):
    return LO + np.asarray(u, float) * (HI - LO)


def heldout_set():
    """Farthest-point selection of C.HELDOUT_N descriptors from a seeded candidate pool in the unit cube. Deterministic; independent of any rollout."""
    rng = np.random.default_rng(C.HELDOUT_SEED)
    pool = rng.uniform(size=(C.CAND_POOL, 4))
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


def make_camera(points, az0_deg, desc, obstacles=None, geom=None, targets=None, needle=None):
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
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = eye
    gnum = (geom.eye_clearance(eye)[0], geom.segment_clearance(eye, targets)[0]) if geom is not None else (None, None)
    return dict(needle_px=needle_px, eye_clear=gnum[0], seg_clear=gnum[1], chain_clear=clr, eye=eye, target=target, R_wc=R, f_px=float(f_px), vfov_deg=float(desc[2]), az_rel=float(desc[0]), el=float(desc[1]), backoff=float(desc[3]),
                dist=float(np.linalg.norm(eye - target)), ndc_edge=edge, box_frac=box_frac, T_wc_sim=T), None


def sample_cameras(points, az0_deg, seed, k=C.K_CAMERAS, n_heldout=C.HELDOUT_SLOTS, max_tries=200, obstacles=None, geom=None, targets=None, needle=None):
    """k fixed cameras for one episode: k - n_heldout from the training region of descriptor space (outside HELDOUT_RADIUS of every held-out point),
    n_heldout drawn within HELDOUT_RADIUS/2 of (distinct) held-out points. Every rejected candidate is logged with its reason."""
    rng = np.random.default_rng([C.HELDOUT_SEED, int(seed)])
    H = heldout_set(); cams, log = [], []
    for slot in range(k):
        held = slot >= k - n_heldout
        for tr in range(max_tries):
            if held:
                u = np.clip(H[((slot - (k - n_heldout)) + tr // 12) % len(H)] + rng.uniform(-1, 1, 4) * C.HELDOUT_RADIUS / 2, 0, 1)   # a held-out point that no admissible camera can realise for this episode is skipped (logged)
            else:
                u = rng.uniform(size=4)
                if np.linalg.norm(H - u, axis=1).min() < C.HELDOUT_RADIUS:
                    continue
                # keep training cameras mutually distinct in descriptor space
                if any(np.linalg.norm(to_unit([c['az_rel'], c['el'], c['vfov_deg'], c['backoff']]) - u) < 0.12 for c in cams):
                    continue
            cam, why = make_camera(points, az0_deg, from_unit(u), obstacles, geom=geom, targets=targets, needle=needle)
            if cam is not None:
                cam['heldout'] = bool(held); cam['unit'] = u.tolist(); cams.append(cam); break
            log.append(dict(slot=slot, tries=tr, reason=why, desc=from_unit(u).tolist()))
        else:
            raise RuntimeError(f'camera slot {slot} found no admissible viewpoint in {max_tries} tries; log={log[-3:]}')
    return cams, log


def descriptor_row(cam, az0_deg):
    d = cam['eye'] - cam['target']
    az_abs = np.degrees(np.arctan2(d[1], d[0])); el = np.degrees(np.arcsin(d[2] / np.linalg.norm(d)))
    return np.array([az_abs, el, cam['dist'] / S * 1000., cam['vfov_deg'], cam['az_rel'], float(cam['heldout'])], np.float32)


def labels_for(cam):
    """Stored per-camera arrays: intrinsics (3,3) and world-from-camera (4,4) with translation in real mm."""
    K = np.array([[cam['f_px'], 0, C.IMG / 2], [0, cam['f_px'], C.IMG / 2], [0, 0, 1.]])
    T = cam['T_wc_sim'].copy(); T[:3, 3] = T[:3, 3] / S * 1000.
    return K, T

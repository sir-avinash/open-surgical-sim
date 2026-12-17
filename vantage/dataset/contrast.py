"""Pixel contrast of task objects against their actual neighbours (check V2 and the generation-time probe).

The rule works on rendered pixels and an instance-id mask. For an object id, the neighbour ring is the band of pixels 1 to 1 + `PIX_RING_PX` pixels outside
the object's mask; tool pixels (id 1) and the object itself are not neighbours. Each neighbour id that holds at least `PIX_GROUP_MIN_FRAC` of the ring (and 10 pixels)
is compared with the object through the CIELAB distance of the mean colours (CIE76, D65) and the ratio of (linear luminance + 0.01); a group passes when
either reaches its threshold, and the sample passes when every group passes.
"""
import numpy as np
from . import config as C

_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
LUMA = np.array([.2126, .7152, .0722])


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def rgb_to_lab(rgb01):
    """sRGB in [0, 1] (..., 3) -> CIELAB (D65)."""
    xyz = srgb_to_linear(rgb01) @ _M.T / _WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e76(rgb_a, rgb_b):
    return float(np.linalg.norm(rgb_to_lab(rgb_a) - rgb_to_lab(rgb_b)))


def luminance_ratio(rgb_a, rgb_b):
    ya, yb = float(srgb_to_linear(rgb_a) @ LUMA), float(srgb_to_linear(rgb_b) @ LUMA)
    return (max(ya, yb) + .01) / (min(ya, yb) + .01)


def pair_ok(rgb_a, rgb_b, delta_e=None, ratio=None):
    de, r = delta_e76(rgb_a, rgb_b), luminance_ratio(rgb_a, rgb_b)
    return bool(de >= (C.PIX_DELTA_E if delta_e is None else delta_e) or r >= (C.PIX_LUM_RATIO if ratio is None else ratio)), de, r


def _dilate(mask, n):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def _erode(mask, n=1):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


def object_contrast(rgb_u8, seg, oid, tool_ids=(1,), neighbour_ids=None):          # tool_ids: instrument ids, never neighbours
    """Contrast sample of object `oid` in one frame: None when the object (or its ring) is not measurable, else
    dict(ok, worst_delta_e, worst_ratio, groups={neighbour id: (delta_e, ratio, ok)}, obj_px).

    `neighbour_ids`: when given, only these ids count as neighbours. The appearance draw can change the table and the recoloured roles but not the fixed colours of other
    objects (six identical rings side by side cannot contrast with each other), so the objects are judged against the surfaces and recoloured roles; the target ball is judged against everything."""
    m = seg == oid
    n = int(m.sum())
    if n < C.PIX_MIN_OBJ_PX:
        return None
    ring = _dilate(m, 1 + C.PIX_RING_PX) & ~_dilate(m, 1) & ~np.isin(seg, list(tool_ids))
    if neighbour_ids is not None:
        ring &= np.isin(seg, list(neighbour_ids))
    if ring.sum() < 30:
        return None
    rgb = np.asarray(rgb_u8)[..., :3].astype(float) / 255.
    obj = rgb[m].mean(0)
    thin = int(_erode(m).sum()) < C.PIX_THIN_CORE_FRAC * n          # a wire 1 to 3 px wide has no interior: every pixel blends with the background
    ids, counts = np.unique(seg[ring], return_counts=True)
    groups, ok = {}, True
    for i, c in zip(ids, counts):
        if c < 10 or c < C.PIX_GROUP_MIN_FRAC * ring.sum():
            continue
        nb = rgb[ring & (seg == i)].mean(0)
        if thin:        # core pixels: the half of the mask farthest (CIELAB) from this neighbour's colour; the mean of a blended wire understates its contrast
            d = np.linalg.norm(rgb_to_lab(rgb[m]) - rgb_to_lab(nb), axis=1)
            obj = rgb[m][d >= np.median(d)].mean(0)
        g_ok, de, r = pair_ok(obj, nb)
        groups[int(i)] = (round(de, 2), round(r, 3), g_ok); ok &= g_ok
    if not groups:
        return None
    return dict(ok=bool(ok), worst_delta_e=min(g[0] for g in groups.values()), worst_ratio=min(g[1] for g in groups.values()), groups=groups, obj_px=n)


def neighbour_set(oid, recolor_roles):
    """Neighbour ids of object `oid`: the static scene, the table / board (0, 2, unregistered) and the recoloured ids (`{id: role}`), except the ids of the object's own role
    (the support surfaces of one role share a single drawn colour, so a tray cannot contrast with the table bodies recoloured like it) and the object itself."""
    own = recolor_roles.get(int(oid))
    cand = {0, 2, -1} | {int(i) for i in recolor_roles}
    return sorted(i for i in cand if i != int(oid) and not (own is not None and recolor_roles.get(i) == own))


def critical_ids(ids, instruments=(1,)):
    """Task-critical object ids of a registered-id map: everything except static (0), the instruments (first arm 1, plus the second arm and the scope arm of the tasks that have them:
    `instruments`) and the table / board (2)."""
    skip = {0, 1, 2, -1} | {int(i) for i in instruments}
    return sorted(int(i) for i in set(ids) if int(i) not in skip)


def contrast_summary(samples):
    """samples: list of object_contrast results (None entries are not visible). -> dict(visible, ok_frac)."""
    vis = [s for s in samples if s is not None]
    return dict(visible=len(vis), total=len(samples), ok_frac=(float(np.mean([s['ok'] for s in vis])) if vis else None))

"""Geometry / cross-view / visibility checks of the toy dataset from the validation-only marker renders (emissive spheres at the tool tips).

usage: python -m vantage.scripts.validate_toy_geometry --dataset-dir DIR --out geometry.json     (no Isaac Sim needed; reads the marker renders)
Checks (thresholds: `vantage.dataset.config.THRESHOLDS`):
  G1 reprojection: projected tool-tip label (stored intrinsics/extrinsics, OpenCV pinhole, pixel centres at +0.5) vs the detected marker centroid in the render.
     Uses frames where the blob is unoccluded: area >= 70% of the expected sphere area. Median <= 1.0 px and p95 <= 2.5 px per camera.
  G2 triangulation: DLT from all cameras that see the marker (>=3) vs the world label; independent of the labels' camera-frame values, and sensitive to time sync.
  G3 tool visibility: the marker is detected (blob area >= 12 px) or the projected tip lies inside the frame with >= 4 px margin; fraction of frames per camera >= 0.95.
"""
import os, sys, json, glob, argparse
import numpy as np
import cv2

GATE_PX = 6.0             # a detection further than this from the projected label is not matched (a systematic geometry error would therefore show as missing matches, which fails below)
R_MARK = 0.012            # sim units, same as render.py


def marker_points(tool, fwd_sim):
    """World marker centres (mm): tool-tip origin plus fwd_sim along the tip-frame +z (jaw axis); fwd 0 = a marker at the tip origin."""
    from scipy.spatial.transform import Rotation
    out = tool[..., :3].copy()
    if fwd_sim:
        q = tool[..., 3:7].reshape(-1, 4)
        out = out + Rotation.from_quat(q).apply([0., 0., fwd_sim / SCALE * 1000.]).reshape(out.shape)
    return out
SCALE = 5.0


def detect(img):
    """Emissive marker = saturated pure green (r, b low, g high); lit green objects of the scene never reach r,b < 60 with g > 200."""
    m = (img[..., 1] > 200) & (img[..., 0] < 60) & (img[..., 2] < 60)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [(cen[i] + 0.5, int(st[i, 4])) for i in range(1, n)]


def project(K, T, p_mm):
    R, t = T[:3, :3], T[:3, 3]
    pc = R.T @ (p_mm - t)
    return np.array([K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]]), pc[2]


def triangulate(Ks, Ts, uvs):
    A = []
    for K, T, uv in zip(Ks, Ts, uvs):
        R, t = T[:3, :3], T[:3, 3]
        P = K @ np.hstack([R.T, (-R.T @ t)[:, None]])
        A.append(uv[0] * P[2] - P[0]); A.append(uv[1] * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.array(A)); X = vt[-1]
    return X[:3] / X[3]


def g1_verdict(cams, th, min_matches=None):
    """G1 verdict from per-camera records ({n_unoccluded, median_px, p95_px, ...}).

    Only cameras with at least `min_matches` unoccluded marker matches are judged (a median or a 95th percentile of fewer samples says little).
    Without any such camera the check has nothing to judge and says so: verdict 'insufficient_samples' with `pass` None, never a silent pass or fail.
    The thresholds (median and p95 reprojection error) are those of `vantage.dataset.config.THRESHOLDS`, unchanged."""
    from vantage.dataset import config as C
    min_matches = C.G1_MIN_MATCHES if min_matches is None else min_matches
    ok = [c for c in cams if c['n_unoccluded'] >= min_matches]
    with_data = [c for c in cams if c['median_px'] is not None]
    out = {'cameras_checked': len(cams), 'cameras_with_data': len(with_data), 'cameras_judged': len(ok), 'min_matches': min_matches,
           'worst_median_px': max([c['median_px'] for c in with_data] or [None]), 'worst_p95_px': max([c['p95_px'] for c in cams if c['p95_px'] is not None] or [None])}
    if not ok:
        out.update({'verdict': 'insufficient_samples', 'pass': None,
                    'note': f'no camera has {min_matches} unoccluded marker matches; render more marker frames (the generator writes at least about {C.MARKER_MIN_FRAMES} per episode) or use longer episodes'})
        return out
    passed = max(c['median_px'] for c in ok) <= th['tip_reproj_median_px'] and max(c['p95_px'] for c in ok) <= th['tip_reproj_p95_px']
    out.update({'verdict': 'pass' if passed else 'fail', 'pass': bool(passed)})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset-dir', help='directory holding markers/*.npz (default: $VANTAGE_DATA_ROOT/raw)'); ap.add_argument('--out', default='geometry.json')
    a = ap.parse_args()
    from vantage.dataset import config as C0
    a.dataset_dir = a.dataset_dir or C0.data_path('raw')
    from vantage.dataset import config as C
    th = dict(C.THRESHOLDS)
    res = {'thresholds': th, 'per_file': {}}
    allm, allp95 = [], []
    for fn in sorted(glob.glob(os.path.join(a.dataset_dir, 'markers', '*.npz'))):
        z = np.load(fn); pix = z['pixels']; K = z['cam_intrinsics']; T = z['cam_world_from_cam']; tool = z['tool_pose_world']; fwd = float(z['marker_fwd_sim']) if 'marker_fwd_sim' in z.files else 0.; mpt = marker_points(tool, fwd)
        ncam, nf = pix.shape[:2]; ntool = tool.shape[1]
        per_cam = []; tri_err = []; vis_frac = []
        for k in range(ncam):
            errs = []; vis = 0; tot = 0
            for j in range(nf):
                dets = detect(pix[k, j])
                allp = [project(K[k], T[k], mpt[j, q])[0] for q in range(ntool)]
                for ti in range(ntool):
                    uv, z_ = project(K[k], T[k], mpt[j, ti])
                    tot += 1
                    if any(q != ti and np.linalg.norm(allp[q] - uv) < 14. for q in range(ntool)):
                        vis += 1; continue     # two tool-tip markers closer than 14 px: association ambiguous, not scored for G1 (still counted in view)
                    inside = 4 <= uv[0] < 252 and 4 <= uv[1] < 252 and z_ > 0
                    rad = K[k, 0, 0] * (R_MARK / SCALE * 1000.) / z_
                    exp_area = np.pi * rad ** 2
                    best = None
                    for c, area in dets:
                        d = np.linalg.norm(c - uv)
                        if area > 2.0 * exp_area: continue          # a large saturated-green scene object, not the sphere
                        if d < GATE_PX and (best is None or d < best[0]): best = (d, c, area)
                    if best and best[2] >= 12 and best[2] <= 2.0 * exp_area:
                        vis += 1
                        if best[2] >= 0.7 * exp_area: errs.append(float(best[0]))
                    elif inside:
                        vis += 1     # in frame but marker hidden behind the jaws / geometry: counts as in view (not a framing failure)
            per_cam.append({'cam': k, 'n_unoccluded': len(errs), 'median_px': float(np.median(errs)) if errs else None,
                            'p95_px': float(np.percentile(errs, 95)) if errs else None, 'in_view_frac': vis / max(tot, 1)})
        # triangulation per frame/tool
        for j in range(nf):
            for ti in range(ntool):
                Ks, Ts, uvs = [], [], []
                for k in range(ncam):
                    uv, z_ = project(K[k], T[k], mpt[j, ti])
                    if any(q != ti and np.linalg.norm(project(K[k], T[k], mpt[j, q])[0] - uv) < 14. for q in range(ntool)): continue
                    rad = K[k, 0, 0] * (R_MARK / SCALE * 1000.) / z_
                    dets = detect(pix[k, j])
                    cand = [(np.linalg.norm(c - uv), c, ar) for c, ar in dets if np.linalg.norm(c - uv) < GATE_PX and 0.7 * np.pi * rad ** 2 <= ar <= 2.0 * np.pi * rad ** 2]
                    if cand:
                        cand.sort(key=lambda x: x[0]); Ks.append(K[k]); Ts.append(T[k]); uvs.append(cand[0][1])
                if len(Ks) >= 3:
                    tri_err.append(float(np.linalg.norm(triangulate(Ks, Ts, uvs) - mpt[j, ti])))
        meds = [c['median_px'] for c in per_cam if c['median_px'] is not None]
        res['per_file'][os.path.basename(fn)] = {'cameras': per_cam, 'triangulation_err_mm_median': float(np.median(tri_err)) if tri_err else None,
                                                 'triangulation_err_mm_p95': float(np.percentile(tri_err, 95)) if tri_err else None, 'triangulated_points': len(tri_err)}
        allm += meds; allp95 += [c['p95_px'] for c in per_cam if c['p95_px'] is not None]
    cams = [c for f in res['per_file'].values() for c in f['cameras']]
    ok_cams = [c for c in cams if c['n_unoccluded'] >= C.G1_MIN_MATCHES]
    res['G1_coverage'] = {'cameras_with_>=5_unoccluded_matches': len(ok_cams), 'of': len(cams)}
    res['G1'] = g1_verdict(cams, th)
    tri = [f['triangulation_err_mm_median'] for f in res['per_file'].values() if f['triangulation_err_mm_median'] is not None]
    res['G2'] = {'worst_file_median_mm': max(tri) if tri else None, 'threshold_mm': th['triangulation_median_mm'], 'pass': bool(tri) and max(tri) <= th['triangulation_median_mm']}
    vf = [c['in_view_frac'] for c in cams]
    res['G3'] = {'min_in_view_frac': min(vf) if vf else None, 'threshold': th['tool_in_frame_frac'], 'pass': bool(vf) and min(vf) >= th['tool_in_frame_frac']}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('G1', 'G2', 'G3')}, indent=1))


if __name__ == '__main__':
    main()

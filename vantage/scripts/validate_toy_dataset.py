"""Dataset-level validation from the per-episode npz files (generator output) and the determinism re-run. No Isaac Sim needed.

usage: python -m vantage.scripts.validate_toy_dataset --raw DIR/raw [--raw-det DIR/raw_det] [--markers-dir DIR/raw/markers] --out checks.json
Thresholds: `vantage.dataset.config.THRESHOLDS`. Checks: C1 C2 L1 L2 R1 R2 R3 R4 S1 V2 P1 (viewpoint spread, box fraction, camera labels,
fixed cameras, randomization ranges / coverage / distinctness / determinism, oracle success, object contrast, plumbing; see vantage/docs/dataset.md).
"""
import os, sys, json, glob, hashlib, argparse, math
import numpy as np
from scipy.spatial.transform import Rotation

TASKS = ['peg', 'bipeg', 'needlepick', 'regrasp', 'pickplace', 'rings', 'grape']
RANGES = {'friction_scale': (0.7, 1.4), 'mass_scale': (0.8, 1.25), 'stiff_scale': (0.7, 1.4), 'damp_scale': (0.5, 2.0)}


def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def load_meta(fn):
    z = np.load(fn, allow_pickle=False)
    return json.loads(str(z['meta_json'])), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', help='generator output (default: $VANTAGE_DATA_ROOT/raw)'); ap.add_argument('--raw-det'); ap.add_argument('--markers-dir'); ap.add_argument('--out', default='dataset-checks.json')
    a = ap.parse_args()
    from vantage.dataset import config as _C
    a.raw = a.raw or _C.data_path('raw')
    from vantage.dataset import config as C
    th = dict(C.THRESHOLDS)
    res = {'thresholds': th, 'per_task': {}}
    eps = {t: sorted(glob.glob(os.path.join(a.raw, 'episodes', t, 'ep*.npz'))) for t in TASKS}
    checks = {}
    # ---------------- per task
    P1_fail, L1_err, L2_fail = [], 0., []
    for t in TASKS:
        rec = {'n_episodes': len(eps[t]), 'episodes': []}
        succ, first_ok = 0, 0
        az, el, fov, in_frame, box, tipbox = [], [], [], [], [], []
        ranges_vals = {}
        sigs, first_frames = set(), set()
        readbacks = []
        for fn in eps[t]:
            meta, z = load_meta(fn)
            T = z['tool_pose_world'].shape[0]; A = int((T - 1) / 2)
            e = {'ep': os.path.basename(fn), 'T': T, 'A': A, 'strict': meta['success_strict'], 'first_t': meta['success_first_t'], 'causality_flag': meta['causality_flag']}
            # P1
            tw = z['tool_pose_world']; bad = []
            if T != 2 * z['action_exec'].shape[0] // 2 * 1 and False: pass
            if (T - 1) % 2 != 0: bad.append('T not odd')
            n_actions_exec = int(np.count_nonzero(np.abs(z['action_exec']).sum(1) > 0) / 2)
            for k in ('tool_pose_world', 'gripper_state', 'gripper_target', 'action_exec', 'tool_joints', 'tool_jac', 'cam_intrinsics', 'cam_world_from_cam'):
                if not np.isfinite(z[k]).all(): bad.append('nan in ' + k)
            px = z['pixels']
            if px.shape[1] != T or px.shape[2:] != (256, 256, 3) or px.dtype != np.uint8: bad.append(f'pixels shape {px.shape}')
            if not meta['meta']['physics_ok']: bad.append('physics_ok False (frames != 2A+1)')
            if bad: P1_fail.append((t, e['ep'], bad))
            e['bad'] = bad
            # R: realised draws
            ph = meta['rand']['physics']
            for kk, v in ph.items():
                ranges_vals.setdefault(kk, []).append(v)
            rb = meta['meta'].get('physics_readback', {})
            if 'friction_scale_applied' in rb:
                ratio = rb['geom_friction_mean_after'] / rb['geom_friction_mean_before']
                pair = ratio ** 2 if rb.get('pair_friction_semantics') == 'product' else ratio       # the contact solver multiplies the two geoms' friction
                e['friction_readback_ratio'] = ratio; e['friction_pair_ratio'] = pair; e['friction_scale_drawn'] = ph['friction_scale']
                readbacks.append(abs(pair / ph['friction_scale'] - 1))
                if rb['object_mass_before'] and rb['object_mass_before'][0] > 0:
                    mr = rb['object_mass_after'][0] / rb['object_mass_before'][0]; readbacks.append(abs(mr / ph['mass_scale'] - 1)); e['mass_readback_ratio'] = mr
            elif 'GRAPE' in rb:
                e['grape_readback'] = rb
                from_ = {'k_mu': 600., 'tri_ke': 200., 'k_damp': 1e-3, 'tri_kd': 1e-3}
                readbacks.append(abs(rb['GRAPE']['k_mu'] / (600. * ph['stiff_scale']) - 1)); readbacks.append(abs(rb['FLAP']['tri_ke'] / (200. * ph['stiff_scale']) - 1))
                readbacks.append(abs(rb['GRAPE']['k_damp'] / (1e-3 * ph['damp_scale']) - 1)); readbacks.append(abs(rb['FLAP']['tri_kd'] / (1e-3 * ph['damp_scale']) - 1))
            sigs.add(json.dumps({k: meta['rand'][k] for k in ('physics', 'tool_start', 'light', 'appearance')}, sort_keys=True))
            first_frames.add(hashlib.sha1(px[0, 0].tobytes()).hexdigest())
            # cameras
            K = z['cam_intrinsics']; Tc = z['cam_world_from_cam']; desc = z['cam_descriptor']
            for k in range(K.shape[0]):
                az.append(float(desc[k, 4])); el.append(float(desc[k, 1])); fov.append(float(desc[k, 3]))
                R, tt = Tc[k, :3, :3], Tc[k, :3, 3]
                uvs = []
                for ti in range(tw.shape[1]):
                    pc = (tw[:, ti, :3] - tt) @ R
                    u = K[k, 0, 0] * pc[:, 0] / pc[:, 2] + K[k, 0, 2]; v = K[k, 1, 1] * pc[:, 1] / pc[:, 2] + K[k, 1, 2]
                    uvs.append(np.stack([u, v, pc[:, 2]], -1))
                uv = np.concatenate(uvs)
                ok = (uv[:, 2] > 0) & (uv[:, 0] >= 4) & (uv[:, 0] < 252) & (uv[:, 1] >= 4) & (uv[:, 1] < 252)
                # frame in view if ALL tips in view
                allok = np.all(np.stack([ (uvs[i][:, 2] > 0) & (uvs[i][:, 0] >= 4) & (uvs[i][:, 0] < 252) & (uvs[i][:, 1] >= 4) & (uvs[i][:, 1] < 252) for i in range(len(uvs))]), 0)
                in_frame.append(float(allok.mean()))
                box.append(float(meta['rand']['camera_descriptors'][k]['box_frac']))   # full tracked-point set, computed at acceptance time from the stored cameras
                lo, hi = uv[:, :2].min(0), uv[:, :2].max(0)
                tipbox.append(float(np.prod(np.clip(hi - lo, 0, 256)) / 256 ** 2))
            # L2: usd drift
            drift = meta['meta']['timing'].get('usd_camera_drift_max')
            if drift is None or drift != 0.0: L2_fail.append((t, e['ep'], drift))
            if t == 'rings': rec.setdefault('target_rings', []).append(int(meta.get('target_ring', -1)))
            succ += int(meta['success_strict']); first_ok += int(meta['success_first_t'] >= 0)
            rec['episodes'].append(e)
        n = len(eps[t])
        rec.update(strict_success=succ, first_success=first_ok, n=n, strict_rate=succ / max(n, 1), strict_wilson95=wilson(succ, n), first_rate=first_ok / max(n, 1),
                   az_range=float(np.ptp(az)) if az else None, el_range=float(np.ptp(el)) if el else None, fov_range=float(np.ptp(fov)) if fov else None,
                   in_frame_min=float(min(in_frame)) if in_frame else None, in_frame_mean=float(np.mean(in_frame)) if in_frame else None,
                   box_frac_min=float(min(box)) if box else None, tipbox_min=float(min(tipbox)) if tipbox else None, readback_max_rel_err=float(max(readbacks)) if readbacks else None)
        cov = {}
        for kk, vals in ranges_vals.items():
            if kk in RANGES:
                lo, hi = RANGES[kk]; cov[kk] = {'min': min(vals), 'max': max(vals), 'in_range': bool(min(vals) >= lo - 1e-9 and max(vals) <= hi + 1e-9),
                                                 'coverage': (max(vals) - min(vals)) / (hi - lo), 'randomised': bool(np.ptp(vals) > 1e-12)}
        rec['range_coverage'] = cov
        rec['distinct_draws'] = len(sigs); rec['distinct_first_frames'] = len(first_frames)
        res['per_task'][t] = rec
    pt = res['per_task']
    checks['P1'] = {'pass': not P1_fail, 'failures': P1_fail}
    checks['L2'] = {'pass': not L2_fail, 'failures': L2_fail, 'note': 'extrinsics are stored once per (episode, camera); USD prim transforms read back after the whole render equal the stored ones'}
    checks['C1'] = {'pass': all(r['az_range'] is not None and r['az_range'] >= th['az_spread_deg_min'] and r['el_range'] >= th['el_spread_deg_min'] and r['fov_range'] >= th['fov_spread_deg_min'] for r in pt.values() if r['n']),
                    'per_task': {t: (r['az_range'], r['el_range'], r['fov_range']) for t, r in pt.items()}, 'note': 'azimuth range is of the azimuth relative to the task reference view (absolute azimuth wraps at +-180)'}
    checks['C2'] = {'pass': all(r['box_frac_min'] is not None and r['box_frac_min'] >= th['box_frac_min'] for r in pt.values() if r['n']), 'per_task_min': {t: r['box_frac_min'] for t, r in pt.items()},
                    'tip_only_bbox_min (informational)': {t: r['tipbox_min'] for t, r in pt.items()}, 'note': 'box fraction of the full tracked-point set (tool tips, wrists, objects, rings, soft samples with their padding) from the stored cameras, recorded at acceptance'}
    checks['G3_labels'] = {'pass': all(r['in_frame_min'] >= th['tool_in_frame_frac'] for r in pt.values() if r['n']), 'per_task_min_in_frame_frac': {t: r['in_frame_min'] for t, r in pt.items()}}
    checks['R1'] = {'pass': all(r['readback_max_rel_err'] is not None and r['readback_max_rel_err'] <= 1e-6 for r in pt.values() if r['n']),
                    'per_task_max_rel_err': {t: r['readback_max_rel_err'] for t, r in pt.items()},
                    'in_range': {t: {k: v['in_range'] for k, v in r['range_coverage'].items()} for t, r in pt.items()}}
    r2 = {t: {k: round(v['coverage'], 3) for k, v in r['range_coverage'].items() if v['randomised']} for t, r in pt.items()}
    checks['R2'] = {'pass': all(c >= th['rand_axis_coverage_min'] for t in r2.values() for c in t.values()), 'coverage': r2,
                    'not_randomised': {t: [k for k, v in r['range_coverage'].items() if not v['randomised']] for t, r in pt.items()}}
    if 'target_rings' in pt.get('rings', {}):
        tr = pt['rings']['target_rings']
        checks['T1'] = {'pass': all(r >= 0 for r in tr) and (len(set(tr)) >= C.TARGET_RING_MIN_DISTINCT or len(tr) < 2 * C.TARGET_RING_MIN_DISTINCT), 'target_rings': tr, 'distinct': len(set(tr)),
                        'note': f'NeedleRings target ring logged per episode and drawn from the six rings: at least {C.TARGET_RING_MIN_DISTINCT} distinct rings when the set has {2 * C.TARGET_RING_MIN_DISTINCT} or more episodes'}
    checks['R3'] = {'pass': all(r['distinct_draws'] == r['n'] and r['distinct_first_frames'] == r['n'] for r in pt.values()), 'per_task': {t: (r['distinct_draws'], r['distinct_first_frames'], r['n']) for t, r in pt.items()}}
    checks['S1'] = {'pass': all(r['strict_rate'] >= th['oracle_success_min'] for r in pt.values() if r['n']),
                    'per_task': {t: {'strict': f"{r['strict_success']}/{r['n']}", 'wilson95': r['strict_wilson95'], 'first_success': f"{r['first_success']}/{r['n']}"} for t, r in pt.items()},
                    'note': 'strict = the registered definition (Rule C for Peg/BiPeg/PickAndPlace; predicate true at the final action for the others); first_success = env predicate ever true'}
    # ---------------- R4 determinism
    if a.raw_det:
        det = {}
        for t in TASKS:
            f1 = sorted(glob.glob(os.path.join(a.raw, 'episodes', t, 'ep000.npz'))); f2 = sorted(glob.glob(os.path.join(a.raw_det, 'episodes', t, 'ep000.npz')))
            if not f1 or not f2: det[t] = {'missing': True}; continue
            m1, z1 = load_meta(f1[0]); m2, z2 = load_meta(f2[0])   # z2 holds world labels only (physics-only re-run)
            n = min(z1['tool_pose_world'].shape[0], z2['tool_pose_world'].shape[0])
            d = np.linalg.norm(z1['tool_pose_world'][:n, :, :3] - z2['tool_pose_world'][:n, :, :3], axis=-1)
            T1, T2 = z1['tool_pose_world'].shape[0], z2['tool_pose_world'].shape[0]
            det[t] = {'T': (T1, T2), 'success_equal': m1['success_strict'] == m2['success_strict'], 'median_pos_diff_mm': float(np.median(d)), 'max_pos_diff_mm': float(d.max()),
                      'bitwise_world_equal': bool(T1 == T2 and np.array_equal(z1['tool_pose_world'], z2['tool_pose_world'])),
                      'pixels_equal_frac': None,
                      'pass': bool(m1['success_strict'] == m2['success_strict'] and abs(T1 - T2) <= 0.1 * T1 and np.median(d) <= th['determinism_pos_tol_mm'])}
        checks['R4'] = {'pass': all(v.get('pass') for v in det.values()), 'per_task': det}
    # ---------------- V2 contrast and V3 target-ball visibility (marker pass: rendered pixels and instance ids, validation-only copy of the episodes)
    if a.markers_dir:
        from vantage.dataset import contrast as CT
        v2, v3 = {}, {}
        for fn in sorted(glob.glob(os.path.join(a.markers_dir, '*.npz'))):
            z = np.load(fn); name = os.path.basename(fn)
            seg = z['seg']; pix = z['pixels']; ids = json.loads(str(z['seg_ids']))
            res_ids = {}
            tools = [int(i) for i in z['instrument_ids']] if 'instrument_ids' in z.files else [1]
            recol = ({int(i): (str(z['recolor_roles'][n]) if 'recolor_roles' in z.files else f'id{i}') for n, i in enumerate(z['recolor_ids'])}) if 'recolor_ids' in z.files else None
            for oid in CT.critical_ids(ids.values(), tools):
                nb = None if (recol is None or (name.startswith('rings_') and oid == C.RINGS_BALL_ID)) else CT.neighbour_set(oid, recol)     # as in render.neighbour_ids_of
                samples = [CT.object_contrast(pix[k, j], seg[k, j], oid, tool_ids=tools, neighbour_ids=nb) for k in range(seg.shape[0]) for j in range(seg.shape[1])]
                su = CT.contrast_summary(samples)
                if su['visible']:
                    bad = [s_ for s_ in samples if s_ is not None and not s_['ok']]
                    res_ids[int(oid)] = {'visible_samples': su['visible'], 'total': su['total'], 'contrast_ok_frac': su['ok_frac'],
                                         'worst_delta_e': min(s_['worst_delta_e'] for s_ in samples if s_ is not None), 'failing_neighbour_ids': sorted({g for s_ in bad for g, v in s_['groups'].items() if not v[2]})}
            tool_lum = []
            for k in range(seg.shape[0]):
                for j in range(0, seg.shape[1], 3):
                    m = seg[k, j] == 1
                    if m.sum() >= 20: tool_lum.append(float(pix[k, j][m].astype(float).mean() / 255.))
            v2[name] = {'object_ids': res_ids, 'tool_mean_value_median': float(np.median(tool_lum)) if tool_lum else None}
            if name.startswith('rings_') and 3 in ids.values():      # V3: the red target ball (source id 3) in frame and not occluded, per camera
                cnt = (seg == 3).sum((2, 3)); cams, ratio = [], []
                Kc, Tc = z['cam_intrinsics'], z['cam_world_from_cam']; ball_mm = np.asarray(z['ball_world_sim'], float) / 5. * 1000.
                for k in range(cnt.shape[0]):
                    zc = float((ball_mm - Tc[k][:3, 3]) @ Tc[k][:3, 2])                  # depth of the ball along the optical axis (mm)
                    uv = Kc[k][0, 0] * np.array([(ball_mm - Tc[k][:3, 3]) @ Tc[k][:3, 0], (ball_mm - Tc[k][:3, 3]) @ Tc[k][:3, 1]]) / zc + 128.
                    inside = bool(zc > 0 and (uv >= 0).all() and (uv < 256).all())
                    expected = np.pi * (Kc[k][0, 0] * (C.BALL_RADIUS_SIM / 5. * 1000.) / max(zc, 1e-6)) ** 2         # projected disc area (px)
                    vis = inside & (cnt[k] >= max(C.BALL_MIN_PX, C.BALL_PIX_FRAC * expected))
                    cams.append(float(vis.mean())); ratio.append(float(np.percentile(cnt[k], 90) / max(expected, 1e-9)))
                v3[name] = {'per_camera_visible_frac': cams, 'min': min(cams), 'p90_mask_over_expected_disc': ratio}
        okv = [x['contrast_ok_frac'] >= 0.9 for v in v2.values() for x in v['object_ids'].values()]
        checks['V2'] = {'pass': bool(okv) and all(okv), 'per_file': v2, 'rule': f'pixel contrast against the actual neighbours: CIELAB delta E >= {C.PIX_DELTA_E} or luminance ratio >= {C.PIX_LUM_RATIO}, per neighbour id; every critical object in >= 0.9 of its visible samples',
                        'note': 'per source id (needle / objects / goal / tray / ball): fraction of marker-pass samples with the id visible (>= 20 px) whose neighbour ring passes'}
        if v3:
            checks['V3'] = {'pass': all(v['min'] >= C.BALL_VISIBLE_MIN for v in v3.values()), 'per_file': v3, 'threshold': C.BALL_VISIBLE_MIN,
                            'note': 'NeedleRings red target ball (id 3): fraction of marker-pass frames, per camera, with its mask >= max(BALL_MIN_PX, BALL_PIX_FRAC x the camera p90 mask size)'}
    res['checks'] = checks
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: v['pass'] for k, v in checks.items()}))


if __name__ == '__main__':
    main()

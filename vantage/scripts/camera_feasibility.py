#!/usr/bin/env python
"""Offline camera feasibility of one task: roll the oracle out (physics only), then evaluate a regular grid of camera descriptors
(azimuth relative to the task's reference view, elevation, vertical fov, back-off) with `cameras.make_camera` and write which descriptors are admissible.

usage: python -m vantage.scripts.camera_feasibility --task rings --seed 1000 --out feas_rings_1000.json
Admissibility is the dataset's own rule set (eye clearance from all scene geometry and the arm chains, tracked points in frame, box fraction, needle wire width).
"""
import os, json, argparse, itertools
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

AZ = np.arange(-180., 181., 15.)
EL = np.arange(15., 86., 10.)
FOV = np.arange(25., 76., 10.)
BACK = (1.0, 1.3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--task', required=True); ap.add_argument('--seed', type=int, default=1000); ap.add_argument('--out', required=True)
    ap.add_argument('--no-grid', action='store_true', help='skip the descriptor grid'); ap.add_argument('--sample', type=int, default=0, help='also draw this many ten-camera sets with the dataset sampler and report their spreads')
    a = ap.parse_args()
    from vantage.dataset import config as C, randomize as RZ, tasks as TK, cameras as CM
    rd = RZ.draw(a.task, a.seed, 0)
    ro = TK.run_rollout(a.task, a.seed, rd, fixes=TK.parse_fixes('default'))
    TK.finalize(ro, scene_rules=True)
    rows = []
    for az, el, fv, bk in ([] if a.no_grid else itertools.product(AZ, EL, FOV, BACK)):
        cam, why = CM.make_camera(ro.points_flat, ro.az0, (az, el, fv, bk), ro.obstacles, geom=ro.geom, targets=ro.view_targets, needle=ro.needle_T)
        rows.append(dict(az=float(az), el=float(el), fov=float(fv), back=bk, ok=cam is not None, why=why,
                         dist_mm=None if cam is None else cam['dist'] / 5. * 1000., backoff=None if cam is None else cam['backoff'], box=None if cam is None else cam['box_frac'],
                         needle_px=None if cam is None else cam['needle_px']))
    sets = []
    for j in range(a.sample):
        cams, log = CM.sample_cameras(ro.points_flat, ro.az0, 3000 + j, max_tries=800, obstacles=ro.obstacles, geom=ro.geom, targets=ro.view_targets, needle=ro.needle_T, task=a.task, ball=ro.ball)
        d = np.stack([CM.descriptor_row(c, ro.az0) for c in cams])
        sets.append(dict(seed=3000 + j, az_rel=d[:, 4].tolist(), el=d[:, 1].tolist(), dist_mm=d[:, 2].tolist(), fov=d[:, 3].tolist(), heldout=d[:, 5].tolist(), rejected=len(log),
                         fallback=sum(bool(c.get('stratum_fallback')) for c in cams), ball_frac=[c.get('ball_frac') for c in cams],
                         spread=dict(az=float(np.ptp(d[:, 4])), el=float(np.ptp(d[:, 1])), fov=float(np.ptp(d[:, 3])), dist=float(np.ptp(d[:, 2])))))
    json.dump(dict(task=a.task, seed=a.seed, az0=ro.az0, strict=bool(ro.success_strict), rows=rows, sets=sets), open(a.out, 'w'))
    print(a.task, a.seed, 'admissible', sum(r['ok'] for r in rows), 'of', len(rows))
    for st in sets:
        print(' set', st['seed'], {k: round(v, 1) for k, v in st['spread'].items()}, 'rejected', st['rejected'], 'fallback', st['fallback'])


if __name__ == '__main__':
    main()

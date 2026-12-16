"""Perception on recorded first frames, scored against ground truth (this script only).

usage: vm_eval_perception.py PROBE_DIR [PROBE_DIR...] [--out s1.json]
"""
import argparse, glob, json, os, sys, time
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from vantage.visuomotor import perception as V, priors as P, rig   # noqa: E402


def load(d, step):
    return [cv2.cvtColor(cv2.imread(os.path.join(d, f'{step:04d}{k}.png')), cv2.COLOR_BGR2RGB) for k in 'LR']


def needle_errors(fit, gt):
    R_gt = Rotation.from_quat(gt['needle_q'])
    c_gt = np.array(gt['needle_c'])
    a = np.linspace(-90, 90, 61)
    est, true = V.arc_world(fit['c'], fit['R'], a), c_gt + P.arc_local(a) @ R_gt.as_matrix().T
    g = lambda c, R, x: c + R.apply(P.arc_local(x))
    chord = lambda R: R.apply(P.arc_local(-90.) - P.arc_local(90.)) / (2 * P.NEEDLE_R)
    ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))
    nz, nz_gt = fit['R'].apply([0, 0, 1.]), R_gt.apply([0, 0, 1.])
    return {'grasp88': float(np.linalg.norm(g(fit['c'], fit['R'], 88.) - g(c_gt, R_gt, 88.))),
            'tip': float(np.linalg.norm(g(fit['c'], fit['R'], -90.) - g(c_gt, R_gt, -90.))),
            'arc_max': float(np.linalg.norm(est - true, axis=1).max()),
            'normal_deg': min(ang(nz, nz_gt), ang(nz, -nz_gt)),
            'rot_deg': float(np.degrees((fit['R'] * R_gt.inv()).magnitude())),
            'chord_deg': ang(chord(fit['R']), chord(R_gt)),
            'ends_correct': bool(ang(chord(fit['R']), chord(R_gt)) < 90)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+'); ap.add_argument('--out')
    o = ap.parse_args()
    cams = rig.stereo_rig()
    rows = []
    for root in o.dirs:
        for d in sorted(glob.glob(os.path.join(root, 'seed*'))):
            kin = json.load(open(os.path.join(d, 'observations.json')))['0']
            gt = json.load(open(os.path.join(d, 'ground_truth.json')))['0']
            imgs = load(d, 0)
            t0 = time.time(); ball = V.detect_ball(imgs, cams); t1 = time.time()
            ring = None if ball is None else V.detect_rings(imgs, cams, ball[:2]); t2 = time.time()
            fit = V.detect_needle(imgs, cams, kin['eef'], kin['jaw']); t3 = time.time()
            row = {'dir': d, 'seconds': {'ball': t1 - t0, 'ring': t2 - t1, 'needle': t3 - t2}}
            row['ball_err'] = None if ball is None else float(np.linalg.norm(ball - gt['goal']))
            if ring is not None:
                a = np.array(gt['ring_a'])
                row.update(ring_err=float(np.linalg.norm(ring['c'] - gt['ring_c'])), ring_rms_px=ring['rms_px'],
                           ring_axis_deg=float(np.degrees(np.arccos(min(1., abs(ring['a'] @ a))))),
                           ring_correct=bool(np.linalg.norm(ring['c'][:2] - np.array(gt['ring_c'])[:2]) < .1))
            if fit is not None:
                row['needle'] = needle_errors(fit, gt)
                row['needle'].update(coverage=fit['coverage'], rms_px=fit['rms_px'], end_margin=fit['end_margin'])
            rows.append(row)
            print(json.dumps(row), flush=True)
    if o.out:
        json.dump(rows, open(o.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

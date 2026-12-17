#!/usr/bin/env python
"""Checks of the viewpoint, contrast and exposure rules from the per-episode json written by the generator.

usage: python -m vantage.scripts.validate_toy_rules --raw DIR/raw --out rules.json
Rules (generation time): pixel contrast probe accepted (`fixed_object_contrast`: every critical object against its neighbours, redraw statistics), eye >= 0.15 sim from any shape, view segment >= 0.03 sim, chain clearance >= 0.5 sim, needle wire >= 1.2 px (needle tasks), contrast_ok for every recoloured role,
exposure card >= 0.30 (or listed), plus the rejection / redraw statistics.
"""
import os, sys, json, glob, argparse
import numpy as np
TASKS = ['peg', 'bipeg', 'needlepick', 'regrasp', 'pickplace', 'rings', 'grape']
NEEDLE_TASKS = ('needlepick', 'regrasp', 'rings')


def lum(c): return float(np.asarray(c, float) @ np.array([.2126, .7152, .0722]))


def contrast_ok(t, o, ratio=2.0, hue=40.):
    import colorsys
    yt, yo = lum(t), lum(o)
    if (max(yt, yo) + .01) / (min(yt, yo) + .01) >= ratio: return True
    ht, st, _ = colorsys.rgb_to_hsv(*t); ho, so, _ = colorsys.rgb_to_hsv(*o)
    return bool(st >= .2 and so >= .2 and abs((ho - ht + .5) % 1. - .5) * 360. >= hue)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', help='generator output (default: $VANTAGE_DATA_ROOT/raw)'); ap.add_argument('--out', default='rules.json'); a = ap.parse_args()
    from vantage.dataset import config as C
    a.raw = a.raw or C.data_path('raw')
    res = {'per_task': {}}
    allok = {'eye_clearance': True, 'view_segment': True, 'chain_clearance': True, 'needle_width': True, 'recolor_contrast': True, 'fixed_object_contrast': True, 'exposure': True}
    for t in TASKS:
        files = sorted(glob.glob(os.path.join(a.raw, 'episodes', t, 'ep*.json')))
        rec = dict(n=len(files), eye_min=None, seg_min=None, chain_min=None, needle_px_min=None, camera_rejections=[], appearance_attempts=[], recolor_bad=[], fixed_bad=[], exposure=[])
        eye, seg, chain, npx = [], [], [], []
        for f in files:
            d = json.load(open(f)); m = d['meta']; r = m['rand']
            for c in r['camera_descriptors']:
                if c.get('eye_clear') is not None: eye.append(c['eye_clear'])
                if c.get('seg_clear') is not None: seg.append(c['seg_clear'])
                if c.get('chain_clear') is not None: chain.append(c['chain_clear'])
                if c.get('needle_px') is not None: npx.append(c['needle_px'])
            rec['camera_rejections'].append(len(m['meta']['camera_rejections']))
            att = r.get('appearance_attempts', [])
            rec['appearance_attempts'].append(len(att))
            tab = r['surface']['color']
            for role, col in (r.get('recolored') or {}).items():
                if not contrast_ok(tab, col): rec['recolor_bad'].append((os.path.basename(f), role))
            cr = r.get('contrast_rule')          # pixel contrast probe at generation time: accepted flag and one record per attempt
            rec.setdefault('contrast_attempts', []).append(len(cr['attempts']) if cr else None)
            if cr and not cr['accepted']: rec['fixed_bad'].append((os.path.basename(f), cr['attempts'][-1]['failing']))
            ex = (r['light'].get('exposure') or {})
            rec['exposure'].append(dict(ep=os.path.basename(f)[2:5], final=ex.get('final_p95'), first=(ex.get('measured') or [None])[0], redraws=ex.get('redraws'), passed=ex.get('passed')))
        rec['eye_min'] = min(eye) if eye else None; rec['seg_min'] = min(seg) if seg else None; rec['chain_min'] = min(chain) if chain else None; rec['needle_px_min'] = min(npx) if npx else None
        if eye and min(eye) < 0.15: allok['eye_clearance'] = False
        if seg and min(seg) < 0.03: allok['view_segment'] = False
        if chain and min(chain) < 0.5: allok['chain_clearance'] = False
        if t in NEEDLE_TASKS and npx and min(npx) < 1.2: allok['needle_width'] = False
        if rec['recolor_bad']: allok['recolor_contrast'] = False
        if rec['fixed_bad']: allok['fixed_object_contrast'] = False
        if any(not e['passed'] for e in rec['exposure']): allok['exposure'] = False
        ca = [x for x in rec.get('contrast_attempts', []) if x is not None]
        rec['contrast_rejection'] = dict(episodes=len(ca), first_probe_accept_frac=(float(np.mean([x == 1 for x in ca])) if ca else None), mean_probes=(float(np.mean(ca)) if ca else None), max_probes=(max(ca) if ca else None),
                                         not_accepted=len(rec['fixed_bad']))
        rec['exposure_first_draw_pass_frac'] = float(np.mean([(e['first'] or 0) >= 0.30 for e in rec['exposure']])) if rec['exposure'] else None
        res['per_task'][t] = rec
    res['checks'] = allok
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps(allok, indent=1))
    for t, r in res['per_task'].items():
        print(t, 'n', r['n'], 'eye_min', r['eye_min'] and round(r['eye_min'], 3), 'seg_min', r['seg_min'] and round(r['seg_min'], 3), 'chain_min', r['chain_min'] and round(r['chain_min'], 2), 'needle_px_min', r['needle_px_min'] and round(r['needle_px_min'], 2),
              'cam_rej', r['camera_rejections'], 'contrast_probes', r.get('contrast_attempts'), 'expo_first_pass', r['exposure_first_draw_pass_frac'])


if __name__ == '__main__':
    main()

"""Grid video (7 tasks x K camera views, one physics rollout per row) and contact sheets, built from the dataset files through the loader.

usage: python -m vantage grid --dataset-dir DS --out-dir DIR [--ep 0] [--tile 128] [--sheet-eps 0,3,5,8]
Outputs: toy_grid_ep{ep}.mp4 (10 fps, H.264 yuv420p, even dims; shorter rollouts hold their last frame with a red HOLD marker, nothing is sped up or cropped),
toy_grid_ep{ep}_t{frac}.png (still of one timestep), contact_<task>.png (several cameras x several randomization draws), grid_info.json (viewpoint spread per row).
"""
import os, sys, json, argparse, subprocess, shutil
import numpy as np
import cv2

ORDER = ['peg', 'bipeg', 'needlepick', 'regrasp', 'pickplace', 'rings', 'grape']
SHORT = {'peg': 'Peg', 'bipeg': 'BiPeg', 'needlepick': 'NeedlePick', 'regrasp': 'NeedleRegrasp', 'pickplace': 'PickAndPlace', 'rings': 'NeedleRings', 'grape': 'GrapePeel'}


def load_loader():
    from vantage.dataset import loader
    return loader


def label(img, text, org=(4, 14), color=(255, 255, 255), scale=0.4):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    global ORDER
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-dir', help='default: $VANTAGE_DATA_ROOT/ds'); ap.add_argument('--out-dir', help='default: $VANTAGE_DATA_ROOT/grid')
    ap.add_argument('--ep', type=int, default=0); ap.add_argument('--tile', type=int, default=128); ap.add_argument('--sheet-eps', default='0,3,5,8')
    ap.add_argument('--still-frac', type=float, default=0.5); ap.add_argument('--tasks', default=','.join(ORDER))
    a = ap.parse_args()
    from vantage.dataset import config as C
    a.dataset_dir = a.dataset_dir or C.data_path('ds'); a.out_dir = a.out_dir or C.data_path('grid')
    ORDER = a.tasks.split(',')
    L = load_loader()
    ds = L.VantageDataset(a.dataset_dir, tasks=ORDER, split='all', W=10, context=1, load_pixels=True, epoch_len=1)
    os.makedirs(a.out_dir, exist_ok=True)
    tile = a.tile; K = None
    views, lens, desc = {}, {}, {}
    import h5py
    for t in ORDER:
        v = ds.read_episode_views(t, a.ep)           # (K,T,256,256,3)
        K = v.shape[0]
        views[t] = np.stack([[cv2.resize(f, (tile, tile), interpolation=cv2.INTER_AREA) for f in cam] for cam in v])
        lens[t] = v.shape[1]
        with h5py.File(os.path.join(a.dataset_dir, t + '.h5'), 'r') as f:
            d = f['cam_descriptor'][a.ep]; desc[t] = d.tolist()
            lens[t + '_success_strict'] = bool(f['ep_success_strict'][a.ep]); lens[t + '_causality'] = f['ep_causality_flag'][a.ep].decode()
    K = max(views[t].shape[0] for t in ORDER)        # tasks with fewer cameras leave their extra tiles black
    Tmax = max(lens[t] for t in ORDER)
    lab_w, head_h = 168, 28
    W, H = lab_w + K * tile, head_h + len(ORDER) * tile
    assert W % 2 == 0 and H % 2 == 0, (W, H)
    path = os.path.join(a.out_dir, f'toy_grid_ep{a.ep}.mp4')
    tmp = path + '.tmp.mp4'
    proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '10', '-i', 'pipe:0', '-an',
                             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    base = np.zeros((H, W, 3), np.uint8)
    for k in range(K): label(base, f'view {k}', (lab_w + k * tile + 4, 18), scale=0.45)
    for r, t in enumerate(ORDER):
        label(base, SHORT.get(t, t), (6, head_h + r * tile + 20), scale=0.5)
        label(base, f'T={lens[t]} fr', (6, head_h + r * tile + 40), scale=0.4, color=(180, 180, 180))
        label(base, 'ok' if lens[t + '_success_strict'] else 'FAILED', (6, head_h + r * tile + 58), scale=0.4, color=(120, 255, 120) if lens[t + '_success_strict'] else (80, 80, 255))
    still_t = int(a.still_frac * (Tmax - 1)); still = None
    for f in range(Tmax):
        img = base.copy()
        for r, t in enumerate(ORDER):
            ft = min(f, lens[t] - 1); hold = f >= lens[t]
            for k in range(views[t].shape[0]):
                tl = views[t][k, ft].copy()
                if hold:
                    cv2.rectangle(tl, (0, 0), (tile - 1, tile - 1), (255, 0, 0), 2); label(tl, 'HOLD', (4, tile - 6), color=(255, 80, 80), scale=0.4)
                if k >= K - 2: cv2.rectangle(tl, (0, 0), (tile - 1, tile - 1), (255, 200, 0), 1) if not hold else None
                img[head_h + r * tile: head_h + (r + 1) * tile, lab_w + k * tile: lab_w + (k + 1) * tile] = tl
            label(img, f'{ft / 10:.1f}s', (lab_w - 44, head_h + r * tile + 16), scale=0.38, color=(200, 200, 255))
        proc.stdin.write(np.ascontiguousarray(img).tobytes())
        if f == still_t: still = img.copy()
    proc.stdin.close(); proc.wait(); os.replace(tmp, path)
    cv2.imwrite(os.path.join(a.out_dir, f'toy_grid_ep{a.ep}_t{int(a.still_frac * 100):02d}.png'), cv2.cvtColor(still, cv2.COLOR_RGB2BGR))
    # viewpoint spread per row (the last 2 views are the held-out region, drawn with a yellow outline)
    spread = {}
    for t in ORDER:
        d = np.array(desc[t])
        spread[t] = {'views': [{'view': k, 'az_abs_deg': round(float(d[k, 0]), 1), 'el_deg': round(float(d[k, 1]), 1), 'dist_mm': round(float(d[k, 2]), 0), 'vfov_deg': round(float(d[k, 3]), 1),
                                'az_rel_deg': round(float(d[k, 4]), 1), 'heldout': bool(d[k, 5])} for k in range(d.shape[0])],
                     'ranges': {'az_deg': float(np.ptp(d[:, 0])), 'el_deg': float(np.ptp(d[:, 1])), 'dist_mm': float(np.ptp(d[:, 2])), 'vfov_deg': float(np.ptp(d[:, 3]))}}
    json.dump({'frames': Tmax, 'tile_px': tile, 'size': [W, H], 'lengths': {t: lens[t] for t in ORDER}, 'viewpoints': spread, 'video_bytes': os.path.getsize(path)},
              open(os.path.join(a.out_dir, 'grid_info.json'), 'w'), indent=1)
    # ---- contact sheets: several cameras x several randomization draws at mid-episode
    eps = [int(e) for e in a.sheet_eps.split(',')]
    for t in ORDER:
        rows = []
        kt = ds.tasks[ds.task_names.index(t)].K
        n_eps = len(ds.tasks[ds.task_names.index(t)].ep_len)
        for e in [e for e in eps if e < n_eps] or list(range(min(n_eps, 4))):       # a small dataset may hold fewer episodes than the default sheet list
            v = ds.read_episode_views(t, e, cams=sorted({c for c in (0, 2, 4, 6, kt - 2, kt - 1) if 0 <= c < kt})); T = v.shape[1]; ti = int(0.5 * (T - 1))
            row = np.hstack([cv2.resize(v[c, ti], (192, 192), interpolation=cv2.INTER_AREA) for c in range(v.shape[0])])
            label(row, f'ep {e} t={ti / 10:.1f}s', (4, 14)); rows.append(row)
        cv2.imwrite(os.path.join(a.out_dir, f'contact_{SHORT.get(t, t)}.png'), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print('wrote', path, W, H, Tmax)


if __name__ == '__main__':
    main()

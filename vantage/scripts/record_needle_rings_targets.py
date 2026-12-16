"""Record one NeedleRings v3 episode per target ring with ONE fixed camera shared by all of them, then compose a 2x2 grid.

record:  python -m vantage.scripts.record_needle_rings_targets record --seed S --camera-points pts.npy --frames DIR --report r.json   (target_ring='random')
points:  python -m vantage.scripts.record_needle_rings_targets points --seeds a,b,c,d --out pts.npy                                    (headless, framing set)
grid:    python -m vantage.scripts.record_needle_rings_targets grid --dirs d1,d2,d3,d4 --reports r1,..,r4 --out grid.mp4 --still still.png
"""
import argparse, json, pathlib, subprocess, sys
import numpy as np

WIDTH, HEIGHT, FPS = 848, 640, 10


def ring_points():
    from vantage.tasks.needle_rings_regrasp import RING_IDS
    return np.array([[x + dx, y + dy, z] for x, y in RING_IDS.values() for dx in (-.025, .025) for dy in (-.025, .025) for z in (3.40, 3.57)])


def points(o):
    from vantage.tasks.needle_rings_regrasp_v3 import NeedleRingsRegraspV3
    from vantage.rendering import presentation as look
    pts = [ring_points()]
    for seed in map(int, o.seeds.split(',')):
        env = NeedleRingsRegraspV3(seed, target_ring='random'); obs = env.reset(seed=seed)
        grab = lambda: pts.append(np.concatenate([look.tip_points(env), look.wrist_points(env), env.needle_frame()[0][None]]))
        grab()
        for _ in range(env.max_episode_steps):
            obs, _, done, info = env.step(env.get_oracle_action(obs)); grab()
            if info['is_success'] or done or env._oracle.phase == 'v3fail': break
        print('framed seed', seed, 'ring', env.target_ring_id(), bool(info['is_success']), flush=True); env.close()
    np.save(o.out, np.concatenate(pts))


def record(o):
    from vantage.rendering.app import start_app
    app = start_app()
    import cv2, omni.usd
    from vantage.tasks import needle_rings_regrasp as task
    from vantage.tasks.needle_rings_regrasp_v3 import NeedleRingsRegraspV3
    from vantage.rendering import presentation as look
    from vantage.scripts.check_needle_rings_targets import verdict
    out = pathlib.Path(o.frames); out.mkdir(parents=True, exist_ok=True)
    env = NeedleRingsRegraspV3(o.seed, target_ring='random'); obs = env.reset(seed=o.seed)
    view = task.NeedleRingsRegraspView(env, omni.usd.get_context().get_stage(), width=WIDTH, height=HEIGHT)
    pres = look.Presentation(env, view, np.load(o.camera_points), surface=look.sample_surface('black', 0), margin=.10)
    rings = ring_points(); n = [0]
    def shoot():
        frame = view.capture(); cv2.imwrite(str(out / f'{n[0]:04d}.png'), cv2.cvtColor(np.ascontiguousarray(frame['rgb'][..., :3]), cv2.COLOR_RGB2BGR))
        pres.record(n[0], np.concatenate([look.tip_points(env), look.wrist_points(env), env.needle_frame()[0][None], rings])); n[0] += 1
    for _ in range(3): view.capture()   # let the renderer settle before the first saved frame
    shoot(); success = False
    for _ in range(env.max_episode_steps):
        obs, _, done, info = env.step(env.get_oracle_action(obs)); success = bool(info['is_success']); shoot()
        if success or done or env._oracle.phase == 'v3fail': break
    rep = {'seed': o.seed, 'frames': n[0], **verdict(env, success), 'camera_eye': pres.eye.tolist(), 'camera_target': pres.target.tolist(),
           'framing_min_margin_ndc': float(pres.min_margin), 'framing_worst_frame': pres.worst, 'size': [WIDTH, HEIGHT]}
    json.dump(rep, open(o.report, 'w'), indent=1); print('RECORDED', rep['ring'], o.seed, rep['strict_pass'], n[0], rep['framing_min_margin_ndc'], flush=True)
    app.close()


def label(img, text, hold):
    import cv2
    y = img.shape[0] - 16   # bottom edge: the top of the frame holds the tools
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    if hold: cv2.putText(img, 'HOLD', (img.shape[1] - 110, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
    return img


def grid(o):
    import cv2
    reps = [json.load(open(p)) for p in o.reports.split(',')]; dirs = [pathlib.Path(d) for d in o.dirs.split(',')]
    assert len(reps) == 4 and len({r['ring'] for r in reps}) == 4, 'need four different target rings'
    assert all(r['strict_pass'] for r in reps), 'refusing to put a failed episode in the grid'
    assert all(np.allclose(r['camera_eye'], reps[0]['camera_eye']) and np.allclose(r['camera_target'], reps[0]['camera_target']) for r in reps), 'cameras differ'
    total = max(r['frames'] for r in reps) + 2 * FPS   # 2 s tail so the longest panel's end pose can be seen
    def compose(k):
        tiles = []
        for r, d in zip(reps, dirs):
            img = cv2.imread(str(d / f"{min(k, r['frames'] - 1):04d}.png"))
            tiles.append(label(img, f"target ring {r['ring']}  seed {r['seed']}", k >= r['frames']))
        g = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        g[HEIGHT - 1:HEIGHT + 1] = 90; g[:, WIDTH - 1:WIDTH + 1] = 90
        return g
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{2 * WIDTH}x{2 * HEIGHT}', '-r', str(FPS),
                            '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', o.out], stdin=subprocess.PIPE)
    for k in range(total): enc.stdin.write(compose(k).tobytes())
    enc.stdin.close(); assert enc.wait() == 0
    cv2.imwrite(o.still, compose(0))
    print('grid', o.out, total, 'frames')


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('points'); p.add_argument('--seeds', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('record'); p.add_argument('--seed', type=int, required=True); p.add_argument('--camera-points', required=True); p.add_argument('--frames', required=True); p.add_argument('--report', required=True)
    p = sub.add_parser('grid'); p.add_argument('--dirs', required=True); p.add_argument('--reports', required=True); p.add_argument('--out', required=True); p.add_argument('--still', required=True)
    o = ap.parse_args(); {'points': points, 'record': record, 'grid': grid}[o.cmd](o)


if __name__ == '__main__':
    main()

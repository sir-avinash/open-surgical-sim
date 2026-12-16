"""Record the gentle PickAndPlaceRL oracle to MP4 (fixed framed camera, seeded table surface).

usage: python -m vantage.scripts.record_pick_place_gentle --seed 0 --video out.mp4 [--marks out.json] [--post 4]
Writes per-frame phase marks (frame index = env step count) so a montage can be cut from the
placement / release / retreat window.
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--video', required=True)
    ap.add_argument('--marks'); ap.add_argument('--post', type=int, default=4)
    o = ap.parse_args()
    from vantage.rendering.app import start_app
    from surgical_sim.envs import make
    from surgical_sim.tasks.timing import action_frame_rate
    from surgical_sim.rendering.video import RgbVideo
    from surgical_sim.rendering.factory import create_view
    from vantage.rendering import presentation as look
    from vantage.oracles.pick_and_place_gentle import GentlePickAndPlaceOracle
    video = RgbVideo(o.video, fps=action_frame_rate('PickAndPlaceRL-v0'))
    app = start_app()
    env = make('PickAndPlaceRL-v0', seed=o.seed, allow_experimental=True, source='dev')
    obs = env.reset(seed=o.seed); pol = GentlePickAndPlaceOracle(); path = [look.tracked_points(env)]; n = 0
    while True:  # pass 1: frame the camera around the whole episode
        obs, _, done, info = env.step(pol(env, obs)); path.append(look.tracked_points(env)); n += 1
        if pol.phase == 'done' or done: break
    n += o.post
    path = np.concatenate(path)
    obs = env.reset(seed=o.seed); pol = GentlePickAndPlaceOracle()
    view = create_view(env, width=848, height=480)
    pres = look.Presentation(env, view, path, surface=look.sample_surface('black', o.seed))
    first = view.capture(); video.write(first['rgb']); pres.record(0, look.tracked_points(env)); pres.measure_contrast(0, first)
    marks = []
    for step in range(n):
        k0 = pol.k
        act = pol(env, obs) if pol.phase != 'done' else np.r_[0., 0., 0., 0., .5]
        marks.append({'frame': step + 1, 'object': k0, 'phase_after_call': pol.phase, 'grip': float(act[4])})
        obs, _, done, info = env.step(act)
        frame = view.capture(); video.write(frame['rgb']); pres.record(step + 1, look.tracked_points(env))
        if step % 15 == 0: pres.measure_contrast(step + 1, frame)
    video.close()
    out = {'framing': pres.summary(), 'seed': o.seed, 'frames': video.frames, 'fps': float(video.fps),
           'final_success': bool(info['is_success']), 'release': pol.rel_log, 'marks': marks}
    if o.marks: json.dump(out, open(o.marks, 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != 'marks'}, default=str), flush=True)
    app.close()


if __name__ == '__main__':
    main()

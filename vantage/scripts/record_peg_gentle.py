"""Record the gentle PegTransfer oracle to MP4 (fixed framed camera, seeded table surface).

usage: python -m vantage.scripts.record_peg_gentle --seed 0 --video out.mp4
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--video', required=True)
    ap.add_argument('--max-steps', type=int, default=120)
    o = ap.parse_args()
    from vantage.rendering.app import start_app
    from surgical_sim.envs import make
    from surgical_sim.tasks.timing import action_frame_rate
    from surgical_sim.rendering.video import RgbVideo
    from surgical_sim.rendering.factory import create_view
    from vantage.rendering import presentation as look
    from vantage.oracles.peg_transfer_gentle import GentlePegOracle
    video = RgbVideo(o.video, fps=action_frame_rate('PegTransfer-v0'))
    app = start_app()
    env = make('PegTransfer-v0', seed=o.seed, allow_experimental=True, source='main')
    obs = env.reset(seed=o.seed); env.max_episode_steps = o.max_steps
    pol = GentlePegOracle(); path = [look.tracked_points(env)]; n = 0
    while True:  # pass 1: frame the camera around the whole episode
        obs, _, done, info = env.step(pol(env, obs)); path.append(look.tracked_points(env)); n += 1
        if pol.retreat_steps >= pol.RETREAT_STEPS or done: break
    path = np.concatenate(path)
    obs = env.reset(seed=o.seed); env.max_episode_steps = o.max_steps; pol = GentlePegOracle()
    view = create_view(env, width=848, height=480)
    pres = look.Presentation(env, view, path, surface=look.sample_surface('black', o.seed))
    first = view.capture(); video.write(first['rgb']); pres.record(0, look.tracked_points(env)); pres.measure_contrast(0, first)
    release_frame = None
    for step in range(n):
        obs, _, done, info = env.step(pol(env, obs))
        frame = view.capture(); video.write(frame['rgb']); pres.record(step + 1, look.tracked_points(env))
        if step % 15 == 0: pres.measure_contrast(step + 1, frame)
        if release_frame is None and pol.phase in ('lean', 'release', 'retreat'): release_frame = step + 1
    video.close()
    print(json.dumps({'framing': pres.summary(), 'seed': o.seed, 'frames': video.frames, 'fps': float(video.fps), 'release_phase_first_frame': release_frame,
                      'release_info': pol.release_info, 'final_success': bool(info['is_success'])}), flush=True)
    app.close()


if __name__ == '__main__':
    main()

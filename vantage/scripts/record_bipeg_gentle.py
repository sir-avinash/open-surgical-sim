"""Record the gentle BiPegTransfer oracle (variant BiPegTransferFar) through the shared presentation path.

usage: python -m vantage.scripts.record_bipeg_gentle --seed 0 --video out.mp4 --montage out.png [--frames-dir dir]
Same recorder path as python -m vantage.scripts.record_peg_gentle: pass 1 simulates without rendering to frame the camera around the whole
episode, pass 2 re-runs the same seed and renders every env step. A 6-frame montage is written from key moments:
  1 handover: second arm closed on the block (confirmed), first arm still holding
  2 handover: first arm opened to its measured minimum opening, block held by the second arm only
  3 first arm withdrawn, second arm carrying over the target peg
  4 block seated on the peg, jaws still closed (release not yet commanded)
  5 second arm jaws at the measured contact-free opening, block seated
  6 after retreat
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--video', required=True)
    ap.add_argument('--montage', required=True); ap.add_argument('--max-steps', type=int, default=220)
    a = ap.parse_args()
    from vantage.rendering.app import start_app
    app = start_app()          # start Kit first: importing pxr consumers earlier crashes it
    import omni.usd
    from surgical_sim.tasks.timing import action_frame_rate
    from surgical_sim.rendering.video import RgbVideo
    from vantage.rendering import presentation as look
    from surgical_sim.rendering.main_psm_external import MainPegTransferView
    from vantage.tasks.bipeg_transfer_far import BiPegTransferFar
    from vantage.oracles.bipeg_transfer_gentle import GentleBiPegOracle
    video = RgbVideo(a.video, fps=action_frame_rate('BiPegTransfer-v0'))
    env = BiPegTransferFar(seed=a.seed); obs = env.reset(seed=a.seed); env.max_episode_steps = a.max_steps
    pol = GentleBiPegOracle(); path = [look.tracked_points(env)]; n = 0; post = 0
    while True:
        obs, _, done, info = env.step(pol(env, obs)); path.append(look.tracked_points(env)); n += 1
        if pol.phase == 'done': post += 1
        if post >= 4 or done or pol.phase == 'abort' or n >= a.max_steps: break
    path = np.concatenate(path)
    obs = env.reset(seed=a.seed); env.max_episode_steps = a.max_steps; pol = GentleBiPegOracle()
    view = MainPegTransferView(env, omni.usd.get_context().get_stage(), width=848, height=480)
    pres = look.Presentation(env, view, path, surface=look.sample_surface('black', a.seed))
    first = view.capture(); video.write(first['rgb']); pres.record(0, look.tracked_points(env)); pres.measure_contrast(0, first)
    keys = {}; frames = {}; phases = []
    for step in range(n):
        ph_before = pol.phase
        obs, _, done, info = env.step(pol(env, obs))
        frame = view.capture(); video.write(frame['rgb']); pres.record(step + 1, look.tracked_points(env))
        if step % 15 == 0: pres.measure_contrast(step + 1, frame)
        ph = pol.phase; phases.append(ph)
        for k, cond in ((1, ph == 'h_open' and ph_before == 'h_confirm'), (2, ph == 'h_clear' and ph_before == 'h_open'),
                        (3, ph == 'descend' and ph_before == 'transport'), (4, ph == 'lean' and ph_before == 'descend'),
                        (5, ph == 'retreat' and ph_before == 'release'), (6, ph == 'done' and ph_before == 'retreat')):
            if cond and k not in keys:
                keys[k] = step + 1; frames[k] = np.array(frame['rgb'])
    if 6 not in keys: keys[6] = n; frames[6] = np.array(frame['rgb'])
    video.close()
    from PIL import Image, ImageDraw
    order = sorted(frames)
    labels = {1: '1 second arm closed on block', 2: '2 first arm opened (min opening)', 3: '3 first arm clear, carrying to peg',
              4: '4 seated on peg, jaws closed', 5: '5 jaws at contact-free opening', 6: '6 after retreat'}
    tiles = []
    for k in order:
        im = Image.fromarray(frames[k][..., :3]).convert('RGB'); d = ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 20], fill=(0, 0, 0)); d.text((6, 4), f'step {keys[k]}  {labels[k]}', fill=(255, 255, 255)); tiles.append(im)
    w, h = tiles[0].size; M = Image.new('RGB', (w * 3, h * 2))
    for i, im in enumerate(tiles[:6]): M.paste(im, ((i % 3) * w, (i // 3) * h))
    M.save(a.montage)
    print(json.dumps({'framing': pres.summary(), 'seed': a.seed, 'frames': video.frames, 'fps': float(video.fps), 'montage_steps': keys,
                      'final_success': bool(info['is_success']), 'handover': pol.handover_info, 'release': pol.release_info}), flush=True)
    app.close()


if __name__ == '__main__':
    main()

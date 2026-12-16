"""Record the NeedlePickCentre oracle to MP4 through the shared presentation path, plus a 4-frame montage.

usage: python -m vantage.scripts.record_needle_pick_centre --pose flat|arched --seed 0 --video out.mp4 --montage out.png [--start-png start.png]
Camera: Presentation fits the (fixed) camera around env.camera()['points'], not around the episode path, so
the camera is known before the episode; the task's goal (image centre) is defined in that camera. The script
aborts if the Presentation eye differs from the task's analytic eye. Montage frames: start, grasp (first
step the needle is held), mid-lift (halfway between grasp and success), end.
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pose', default='flat'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--video', required=True); ap.add_argument('--montage'); ap.add_argument('--start-png')
    o = ap.parse_args()
    from vantage.rendering.app import start_app
    app = start_app()  # Isaac must start before the physics/render modules are imported
    import cv2, omni.usd
    from surgical_sim.tasks.timing import action_frame_rate
    from surgical_sim.rendering.video import RgbVideo
    from vantage.rendering import presentation as look
    from vantage.rendering.needle_pick_centre_view import NeedlePickCentreView
    from vantage.tasks.needle_pick_centre import NeedlePickCentre
    from vantage.tasks import needle_pick_centre as task
    look.ELEVATION_MIN = task.CAMERA_ELEV   # task camera elevation (30 deg, the view's native one) instead of Presentation's 45 deg floor
    video = RgbVideo(o.video, fps=action_frame_rate('NeedlePick-v0'))
    env = NeedlePickCentre(seed=o.seed, pose=o.pose)
    obs = env.reset(seed=o.seed)
    view = NeedlePickCentreView(env, omni.usd.get_context().get_stage(), width=848, height=480)
    pres = look.Presentation(env, view, env.camera()['points'], surface=look.sample_surface('black', o.seed))
    err = float(np.linalg.norm(pres.eye - env.camera()['eye']) + np.linalg.norm(pres.target - env.camera()['target']))
    assert err < 1e-4, f'Presentation camera differs from the task camera by {err}'
    assert abs(pres.intrinsics.tan_v - env.camera()['intr'].tan_v) < 1e-5, (pres.intrinsics.tan_v, env.camera()['intr'].tan_v)
    frames = []
    first = view.capture(); video.write(first['rgb']); frames.append(first['rgb'].copy()); pres.record(0, look.tracked_points(env)); pres.measure_contrast(0, first)
    held_idx = None; ph = {}
    for step in range(env.max_episode_steps):
        obs, _, done, info = env.step(env.get_oracle_action(obs))
        frame = view.capture(); video.write(frame['rgb']); frames.append(frame['rgb'].copy()); pres.record(step + 1, look.tracked_points(env))
        if step % 15 == 0: pres.measure_contrast(step + 1, frame)
        m = info['metrics']; ph.setdefault(m['phase'], step + 1)
        if m['held'] and held_idx is None: held_idx = step + 1
        if info['is_success'] or done: break
    end = len(frames) - 1
    for _ in range(6):
        video.write(view.capture()['rgb'])
    video.close()
    idx = [0, held_idx, (held_idx + end) // 2, end]
    if o.montage:
        tiles = []
        for lab, i in zip(('start', 'grasp', 'mid-lift', 'end'), idx):
            img = cv2.cvtColor(np.ascontiguousarray(frames[i][..., :3]), cv2.COLOR_RGB2BGR)
            cv2.putText(img, f'{lab} (step {i})', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        cv2.imwrite(o.montage, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    if o.start_png:
        cv2.imwrite(o.start_png, cv2.cvtColor(np.ascontiguousarray(frames[0][..., :3]), cv2.COLOR_RGB2BGR))
    m = env.trace[-1]
    print(json.dumps({'framing': pres.summary(), 'pose': env.pose, 'seed': o.seed, 'frames': video.frames, 'fps': float(video.fps), 'phase_first_step': ph,
                      'montage_steps': idx, 'success': bool(info['is_success']), 'final': m,
                      'max_tool_support_depth_sim': env.meter.max_contact_depth, 'tool_support_contact_ticks': env.meter.tool_support_contacts},
                     default=float), flush=True)
    app.close()


if __name__ == '__main__':
    main()

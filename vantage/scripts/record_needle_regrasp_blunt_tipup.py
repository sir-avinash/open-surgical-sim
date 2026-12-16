"""Record the NeedleRegraspBluntTipUp oracle through the shared presentation path (no target ball).

usage: python -m vantage.scripts.record_needle_regrasp_blunt_tipup --seed 0 --out video.mp4 --marks marks.json
marks.json holds frame indices for the montage: start, first_grasp, handover (tool 1 releases), withdraw (tool 1 gone),
turn_30 / turn_60 / turn_90 (tool 2 wrist turn stages), end (final hold).
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', required=True); ap.add_argument('--marks')
    a = ap.parse_args()
    from vantage.rendering.app import start_app
    app = start_app()
    from surgical_sim.rendering.video import RgbVideo
    from vantage.rendering import presentation as look
    from surgical_sim.tasks.timing import action_frame_rate
    from surgical_sim.tasks.oracle import oracle_action
    from vantage.validation import camera_checks as cc
    from vantage.tasks.needle_regrasp_blunt_tipup import NeedleRegraspBluntTipUp, NeedleRegraspBluntTipUpView
    import omni.usd
    env = NeedleRegraspBluntTipUp(seed=a.seed); obs = env.reset(seed=a.seed)
    ends = lambda: np.array([env.needle_point(a) for a in (-90., -45., 0., 45., 90.)])  # whole needle stays in frame, not just its centre
    path = [look.tracked_points(env), ends()]
    for _ in range(env.max_episode_steps):
        obs, _, done, info = env.step(oracle_action(env, obs)); path.append(look.tracked_points(env)); path.append(ends())
        if done or (info.get('is_success') and sum(env._wp_done) >= len(env._waypoints)):break
    path = np.concatenate(path); obs = env.reset(seed=a.seed)
    view = NeedleRegraspBluntTipUpView(env, omni.usd.get_context().get_stage(), width=848, height=480)
    pres = look.Presentation(env, view, path, surface=look.sample_surface('black', a.seed))
    v = cc.forward_from_eye_target(pres.eye, pres.target)
    video = RgbVideo(a.out, fps=action_frame_rate('NeedleRegrasp-v0'))
    rows = [cc.step_angles(env.robot, v)]; video.write(view.capture()['rgb']); ok = None; marks = {'start': 0}; meas = [env.measure()]
    for s in range(env.max_episode_steps):
        obs, _, done, info = env.step(oracle_action(env, obs)); fr = view.capture(); video.write(fr['rgb']); pres.record(s + 1, look.tracked_points(env))
        (pres.measure_contrast(s + 1, fr) if s % 15 == 0 else None); rows.append(cc.step_angles(env.robot, v)); meas.append(env.measure())
        nd = sum(env._wp_done)
        for key, k in (('first_grasp', 1), ('withdraw', 6), ('turn_30', 8), ('turn_60', 9), ('turn_90', 10)):
            if nd >= k and key not in marks:marks[key] = s + 1
        if any(e['event'] == 'release' and e['arm'] == 0 for e in env.grasp_events) and 'handover' not in marks:marks['handover'] = s + 1
        if info.get('is_success') and ok is None:ok = s + 1
        if done or (ok is not None and sum(env._wp_done) >= len(env._waypoints) and s + 1 >= ok + 3):break
    marks['end'] = video.frames - 1
    video.close()
    if a.marks:json.dump(marks, open(a.marks, 'w'))
    print(json.dumps({'framing': pres.summary(), 'video': str(video.path), 'frames': video.frames, 'first_success': ok, 'marks': marks,
                      'camera_forward_from_presentation': v.tolist(), 'summary': cc.episode_summary(rows), 'final_measure': meas[-1]}, default=float))


if __name__ == '__main__':
    main()

"""Record one GrapePeel oracle episode to MP4 through the shared presentation path (fixed camera, black table).

usage: python -m vantage.scripts.record_grape_peel --seed 0 --video out.mp4 [--montage m.png] [--report r.json] [--still still.png]
Pass 1 (no rendering) runs the episode to collect tool-tip, grape and flap positions and fits ONE fixed camera
(presentation.Presentation.fit_camera, margin --margin) so the grape, flap and both tool tips stay in frame from start to finish.
Pass 2 replays the seeded episode and renders 4 frames per action (physics ticks, frame_hook).
The grape/flap meshes are render-only (vantage/rendering/grape_peel_view.py); physics and particles are unchanged.
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--video', required=True)
    ap.add_argument('--surface', default='black')
    ap.add_argument('--margin', type=float, default=.08)
    ap.add_argument('--width', type=int, default=848)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--max-steps', type=int, default=170)
    ap.add_argument('--tail', type=int, default=3, help='actions recorded after the oracle finishes')
    ap.add_argument('--az', type=float, default=-25., help='camera azimuth (deg, from +x toward +y) around the grape; the repo default view is az 0')
    ap.add_argument('--elev', type=float, default=45., help='camera elevation (deg); presentation.py clamps to >= 45')
    ap.add_argument('--dome', type=float, default=40., help='dome fill intensity (PRES_DOME); default presentation value is 100. Lower keeps the dark-steel tools dark')
    ap.add_argument('--path-cache', help='npz file: reuse (or save) the pass-1 framing points')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--stop-stage', help='stop the episode when the oracle enters this stage (e.g. grasp) for a cheap tear-only crop run')
    ap.add_argument('--still'); ap.add_argument('--montage'); ap.add_argument('--report')
    o = ap.parse_args()
    os.environ.setdefault('PRES_DOME', str(o.dome))   # read by presentation.py at import: recorder-local, other tasks unchanged
    from vantage.rendering.app import start_app
    app = start_app()
    import omni.usd
    from vantage.tasks.grape_peel import GrapePeel
    from surgical_sim.rendering.video import RgbVideo
    from vantage.rendering import presentation as look
    from vantage.rendering.grape_peel_view import GrapeView, GrapeSkin, FlapSlab

    def episode(env, hook=None):
        env.frame_hook = hook
        obs = env._get_obs(); first = None; fl = {}; extra = 0
        for step in range(o.max_steps):
            obs, _, done, info = env.step(env.get_oracle_action(obs))
            fl = info['flags']
            if fl['success'] and first is None: first = step + 1
            if o.stop_stage and env._phase_name == o.stop_stage: break
            if env.plan_finished(): extra += 1
            if extra > o.tail or done: break
        return first, fl

    def pts(env):
        return (look.tip_points(env), np.concatenate([env.grape_pos()[::12], env.flap_pos()]), look.wrist_points(env))

    if o.path_cache and os.path.exists(o.path_cache):
        path = np.load(o.path_cache)['path']
    else:
        env = GrapePeel(seed=o.seed)
        steps = [pts(env)]
        episode(env, lambda: steps.append(pts(env)))
        path = look.window_points(steps, 10.)
        if o.path_cache: np.savez(o.path_cache, path=path)
    env = GrapePeel(seed=o.seed, MEASURE=True)
    stage = omni.usd.get_context().get_stage()
    grape = GrapeSkin(stage, '/GrapePeel/Grape', env); flap = FlapSlab(stage, '/GrapePeel/Flap', env)
    view = GrapeView(env, stage, root='/GrapeScene', grape=grape, flap=flap, width=o.width, height=o.height)
    az, el = np.deg2rad(o.az), np.deg2rad(o.elev)
    view.default_target = np.array(env.gC) + [0, 0, .02]
    view.default_eye = view.default_target + .4 * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    view._sync_camera()
    pres = look.Presentation(env, view, path, margin=o.margin, min_gain=.05, surface=look.sample_surface(o.surface, o.seed))
    rec = []; keep = {}; video = RgbVideo(o.video, fps=20) if not o.no_video else None; n = [0]
    frame0 = view.capture()
    if video: video.write(frame0['rgb'])
    if o.still:
        from PIL import Image; Image.fromarray(np.asarray(frame0['rgb'])[..., :3]).save(o.still)
    def grab():
        fr = view.capture()
        if video: video.write(fr['rgb'])
        ph = env._phase_name
        keep[ph] = fr['rgb'].copy()
        keep.setdefault(ph + '_first', fr['rgb'].copy())
        tf = env.tear_fraction()
        if ph == 'steady' and tf == 0: keep['t_intact'] = fr['rgb'].copy()
        for thr, key in ((.3, 't30'), (.5, 't50'), (.7, 't70'), (.97, 't100')):
            if tf >= thr and key not in keep: keep[key] = fr['rgb'].copy(); keep[key + '_tf'] = tf; keep[key + '_tip'] = env.tip_xyz[0].copy()
        if env.tear_progress > 0 and 'tipstart' not in keep: keep['tipstart'] = fr['rgb'].copy(); keep['tipstart_tip'] = env.tip_xyz[0].copy()
        if ph == 'peel' and 'peelstart' not in keep: keep['peelstart'] = fr['rgb'].copy()
        pts_now = np.concatenate([look.tip_points(env), env.flap_pos()[::6], env.grape_pos()[::40]])
        rec.append((n[0], ph, pres.record(n[0], pts_now), look.mask_width_fraction(fr['mask'], 3)))
        if n[0] % 40 == 0: pres.measure_contrast(n[0], fr)
        n[0] += 1
    first, fl = episode(env, grab)
    if video: video.close()
    if o.montage:
        from PIL import Image, ImageDraw
        names = [('approach', 'approach'), ('steady', 'left presses grape'), ('tear', 'tear (right tool drags along seam)'), ('grasp', 'grasp tab'), ('peel', 'peel'), ('hold', 'carry + hold')]
        tiles = []
        for key, label in names:
            if key not in keep: continue
            im = Image.fromarray(np.asarray(keep[key])[..., :3]).resize((636, 360))
            ImageDraw.Draw(im).text((8, 8), label, fill=(255, 255, 255)); tiles.append(im)
        sheet = Image.new('RGB', (636 * 3, 360 * ((len(tiles) + 2) // 3)))
        for i, t in enumerate(tiles): sheet.paste(t, ((i % 3) * 636, (i // 3) * 360))
        sheet.save(o.montage)
    if o.montage:
        # close-up tear montage: crops around the strip from the same fixed camera frames
        P = env.flap_rest
        ndc, _ = look.project(P, pres.eye, pres.rot, pres.intrinsics)
        h, w = np.asarray(keep['t_intact']).shape[:2] if 't_intact' in keep else (o.height, o.width)
        px = np.c_[(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h]
        c = (px.min(0) + px.max(0)) / 2; half = max((px.max(0) - px.min(0)).max() / 2 * 1.9, 60)
        hw = half * 1.0; hh = hw * h / w
        box = [int(max(c[0] - hw, 0)), int(max(c[1] - hh, 0)), int(min(c[0] + hw, w)), int(min(c[1] + hh, h))]
        from PIL import Image, ImageDraw
        tt = []
        for key, label in (('t_intact', 'skin intact'), ('t30', 'tear 30%'), ('t50', 'tear 50%'), ('t70', 'tear 70%'), ('t100', 'fully torn'), ('peelstart', 'peel starting')):
            if key not in keep: continue
            im = Image.fromarray(np.asarray(keep[key])[..., :3]).crop(box).resize((636, 360), Image.LANCZOS)
            ImageDraw.Draw(im).text((8, 8), label, fill=(255, 255, 255)); tt.append(im)
        if tt:
            sheet = Image.new('RGB', (636 * 3, 360 * ((len(tt) + 2) // 3)))
            for i, t in enumerate(tt): sheet.paste(t, ((i % 3) * 636, (i // 3) * 360))
            sheet.save(o.montage.replace('.png', '_tear.png'))
    if o.montage:
        tt = []
        half_world = 0.035
        for key, label in (('tipstart', 'puncture at seam start'), ('t30', 'tip in the cut, 30 %'), ('t50', '50 %'), ('t70', '70 %')):
            if key not in keep: continue
            tip = keep[key + '_tip']
            pts3 = np.array([tip, tip + [half_world, 0, 0], tip + [0, half_world, 0], tip + [-half_world, 0, 0], tip + [0, -half_world, 0]])
            ndc, _ = look.project(pts3, pres.eye, pres.rot, pres.intrinsics)
            h, w = np.asarray(keep[key]).shape[:2]
            px = np.c_[(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h]
            hw = max(np.abs(px[1:] - px[0]).max() * 1.2, 40); hh = hw * h / w
            box = [int(max(px[0, 0] - hw, 0)), int(max(px[0, 1] - hh, 0)), int(min(px[0, 0] + hw, w)), int(min(px[0, 1] + hh, h))]
            from PIL import Image, ImageDraw
            im = Image.fromarray(np.asarray(keep[key])[..., :3]).crop(box).resize((636, 360), Image.LANCZOS)
            ImageDraw.Draw(im).text((8, 8), label, fill=(255, 255, 255)); tt.append(im)
        if tt:
            from PIL import Image
            sheet = Image.new('RGB', (636 * 2, 360 * ((len(tt) + 1) // 2)))
            for i, t in enumerate(tt): sheet.paste(t, ((i % 2) * 636, (i // 2) * 360))
            sheet.save(o.montage.replace('.png', '_tip.png'))
    rep = env.episode_report()
    out = {'seed': o.seed, 'frames': n[0] + 1, 'tear': rep.get('tear'), 'tear_causality': rep.get('tear_causality'), 'insertion_overall': (rep.get('insertion') or {}).get('overall'), 'envelope_ok': (rep.get('insertion') or {}).get('envelope_ok'), 'first_success': first, 'final_flags': {k: (float(v) if not isinstance(v, bool) else v) for k, v in fl.items()},
           'framing': {k: v for k, v in pres.summary().items() if k not in ('contrast', 'roles', 'surface')}, 'camera': 'fixed',
           'flesh_faces': grape.n_flesh, 'skin_faces': grape.n_skin, 'roles': pres.roles,
           'frames_with_tool_outside': [(f, ph, round(m, 3)) for f, ph, m, w in rec if m < 0],
           'grape_width_fraction_median': float(np.median([w for *_, w in rec if w > 0] or [0]))}
    if o.report: json.dump({**out, 'penetration': rep.get('insertion')}, open(o.report, 'w'), indent=1)
    print(json.dumps(out), flush=True)
    app.close()


if __name__ == '__main__':
    main()

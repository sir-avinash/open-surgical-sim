"""Run the NeedleRings visuomotor controller in the simulator and SCORE it with ground truth.

This is the evaluation script: it is the only place ground truth is read. The controller runs in a separate process
(vm_controller_worker.py) and receives two RGB images (when it asks), two tool-yaw-link poses and two jaw angles.

Scoring: the unchanged NeedleRingsRegraspV3 success predicate. That predicate reads `env._oracle.phase` and
`.pull_target_reached` to know when to evaluate the pull-out, so a shim maps the controller's stage names to the
oracle's phase names (exactly the role the oracle's own phases play). On top of it, a run only counts when the wire was
truly through the target ring before the pull, with zero tool-tool contact and zero needle-ring penetration.

usage: python -m vantage.scripts.vm_run --seeds 0 --out result.json [--video v.mp4] [--record DIR] [--inject-pick-offset 0.02]
                 [--env-kw JSON] [--max-steps 620]
"""
import argparse, faulthandler, json, os, sys, time
import numpy as np


PHASE = {'look': 'approach', 'approach': 'approach', 'descend': 'descend', 'close': 'close', 'verify_grasp': 'lift', 'regrasp': 'regrasp',
         'to_start': 'v3_to_start', 'sweep': 'v3_sweep1', 'verify_threaded': 'v3_l_pre', 'left_approach': 'v3_l_pre', 'left_advance': 'v3_l_adv',
         'left_close': 'v3_l_close', 'pull': 'v3_pull', 'verify_pulled': 'v3_present', 'present': 'v3_present', 'upright': 'v3_upright',
         'right_approach': 'v3_r_pre', 'right_advance': 'v3_r_adv', 'right_close': 'v3_r_close', 'final': 'v3_final', 'hold': 'v3_hold'}


class PhaseShim:
    def __init__(self):
        self.phase = 'approach'; self.pull_target_reached = False; self.retries = 0; self.C = np.zeros(3); self.hwn = None; self.releases = 0; self._stage = None

    def update(self, cmd):
        s = cmd['stage']
        if s == 'release':
            if self._stage != 'release': self.releases += 1
            self.phase = 'v3_r_open' if self.releases == 1 else 'v3_l_open'
        else:
            self.phase = PHASE.get(s, self.phase)
        if s in ('verify_pulled', 'present'): self.pull_target_reached = True
        if cmd['status'] == 'failed': self.phase = 'v3fail'
        self._stage = s
        if cmd['overlay']['arc_centre'] is not None:     # the env's report calls .tolist() on these
            self.C = cmd['overlay']['arc_centre']; self.hwn = cmd['overlay']['plane']


def overlay_image(img, cams, cmd, eef, step):
    import cv2
    from scipy.spatial.transform import Rotation
    from vantage.visuomotor import perception as V, priors as P
    out = np.ascontiguousarray(img).copy(); cam = cams[0]; o = cmd['overlay']
    px = lambda p: tuple(int(v) for v in np.round(cam.project(p)))
    if o['ball'] is not None:
        cv2.circle(out, px(o['ball']), 22, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, 'target', (px(o['ball'])[0] + 26, px(o['ball'])[1] + 8), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
    if o['ring'] is not None:
        c, a = o['ring']; u = np.cross(a, [0, 0, 1.]); u /= np.linalg.norm(u); v = np.cross(a, u)
        phi = np.linspace(0, 2 * np.pi, 60)
        cv2.polylines(out, [cam.project(c + P.RING_R * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.arrowedLine(out, px(c), px(c + .05 * a), (0, 255, 0), 2, cv2.LINE_AA)
    if o['needle'] is not None:
        c, q = o['needle']; R = Rotation.from_quat(q)
        pts = cam.project(V.arc_world(c, R, np.linspace(-90, 90, 61))).astype(np.int32)
        cv2.polylines(out, [pts], False, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(out, tuple(int(v) for v in pts[0]), 6, (255, 80, 80), -1)       # sharp end
        cv2.circle(out, tuple(int(v) for v in pts[-1]), 6, (80, 160, 255), -1)     # blunt end
    if o['arc_centre'] is not None:
        cv2.drawMarker(out, px(o['arc_centre']), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
    for arm, e in enumerate(eef):
        R = Rotation.from_quat(e[3:]).as_matrix()
        tip = e[:3] + R[:, 1] * P.JAW_LENGTH
        for k, col in enumerate(((255, 60, 60), (60, 255, 60), (60, 120, 255))):
            cv2.line(out, px(tip), px(tip + .03 * R[:, k]), col, 2, cv2.LINE_AA)
        cv2.putText(out, 'RL'[arm], px(e[:3]), 0, .9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"step {step}  stage: {cmd['stage']}  [{cmd['status']}]", (24, 46), 0, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    if cmd['reason']:
        cv2.putText(out, cmd['reason'][:80], (24, 90), 0, 1., (255, 120, 120), 2, cv2.LINE_AA)
    return out


def truth(env):
    from vantage.scripts import vm_sim
    g = vm_sim.ground_truth(env)
    passed, _ = env.passage(); m = env.measure()
    g.update(ring_passed=bool(passed), tip_up_deg=m['tip_up_deg'], jaw_touch=[bool(env.jaw_touch(a)) for a in (0, 1)],
             jaw_wire_dist=[float(env.grasp_arc(a)[1]) for a in (0, 1)], jaw_angle=vm_sim.kinematics(env)[1])
    return g


def score_log(log, gt):
    """Compare every visual gate and needle estimate of the controller with ground truth at the same step."""
    from scipy.spatial.transform import Rotation
    from vantage.visuomotor import priors as P
    from vantage.scripts.vm_eval_perception import needle_errors
    rows = []
    for e in log:
        g = gt.get(e['t'])
        if g is None: continue
        row = {k: v for k, v in e.items() if k not in ('c', 'q', 'a', 'ball')}
        if e['kind'] == 'ring':
            row['err_centre'] = float(np.linalg.norm(e['c'] - g['ring_c']))
            row['err_axis_deg'] = float(np.degrees(np.arccos(min(1., abs(e['a'] @ g['ring_a'])))))
        elif 'q' in e:
            err = needle_errors({'c': e['c'], 'R': Rotation.from_quat(e['q'])}, g)
            row['err'] = {k: err[k] for k in ('tip', 'arc_max', 'rot_deg', 'chord_deg', 'ends_correct')}
        kind = e['kind']
        if kind == 'gate_grasp': truth_ = 0 in g['welds']
        elif kind == 'gate_threaded': truth_ = g['ring_passed']
        elif kind == 'gate_left': truth_ = 1 in g['welds']
        elif kind == 'gate_right': truth_ = 0 in g['welds']
        elif kind == 'gate_pulled': truth_ = not g['ring_passed']
        elif kind == 'gate_tip_up': truth_ = g['tip_up_deg'] <= 10.; row['true_tip_up_deg'] = g['tip_up_deg']
        else: truth_ = None
        if truth_ is not None:
            row['env_at_gate'] = {k: g[k] for k in ('jaw_touch', 'jaw_wire_dist', 'jaw_angle', 'welds')}
            row['truth'] = bool(truth_); row['agrees'] = bool(truth_) == bool(e['passed'])
        rows.append(row)
    return rows


def jsonable(x):
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
    return x


def run_episode(o, seed, env_kw):
    import cv2, pickle
    from scipy.spatial.transform import Rotation
    from vantage.scripts import vm_sim
    from vantage.scripts.vm_client import ControllerProcess
    from vantage.tasks import needle_rings_regrasp_v3 as v3
    env = v3.NeedleRingsRegraspV3(seed, max_episode_steps=o.max_steps, **env_kw)
    env._get_obs()
    shim = PhaseShim(); env._oracle = shim
    view = vm_sim.StereoView(env, seed)
    errlog = open(o.out + f'.controller_seed{seed}.log', 'w')
    ctl = ControllerProcess(view.cams, inject_pick_offset=o.inject_pick_offset, stderr=errlog)
    video = None
    if o.video:
        from surgical_sim.rendering.video import RgbVideo
        path = o.video.replace('{seed}', str(seed))
        if os.path.exists(path): os.remove(path)        # RgbVideo refuses to overwrite
        video = RgbVideo(path, fps=10)
    if o.record: os.makedirs(os.path.join(o.record, f'seed{seed}'), exist_ok=True)
    gt, stream, render_s, ctl_s, stage_first = {}, [], [], [], {}
    want, success_step, info, cmd = True, None, {}, None
    t0 = time.time()
    for step in range(1, o.max_steps + 1):
        faulthandler.dump_traceback_later(600, repeat=False)
        eef, jaw = vm_sim.kinematics(env)
        imgs = None
        if want or video is not None:
            t = time.time(); imgs = view.images(); render_s.append(time.time() - t)
        gt[step] = truth(env)
        t = time.time(); cmd = ctl.step(eef, jaw, imgs if want else None); dt = time.time() - t
        ctl_s.append((want, dt))
        if o.record:
            f = None
            if want:
                f = f'seed{seed}/{step:04d}.npz'; np.savez_compressed(os.path.join(o.record, f), L=imgs[0], R=imgs[1])
            stream.append({'eef': eef, 'jaw': jaw, 'images': f, 'action': cmd['action'], 'pose': cmd['pose'], 'stage': cmd['stage'], 'want_images': cmd['want_images']})
        want = cmd['want_images']
        shim.update(cmd)
        stage_first.setdefault(cmd['stage'], step)
        if video is not None:
            small = [cv2.resize(x, (720, 540), interpolation=cv2.INTER_AREA) for x in (imgs[0], overlay_image(imgs[0], view.cams, cmd, eef, step))]
            video.write(np.hstack(small))
        env.pose_override = {a: (p, Rotation.from_quat(q)) for a, (p, q) in cmd['pose'].items()}
        _, _, done, info = env.step(cmd['action'])
        if info['is_success'] and success_step is None: success_step = step
        # run until the controller itself finishes (it cannot know the env's predicate), not until success
        if done or cmd['status'] != 'running': break
    faulthandler.cancel_dump_traceback_later()
    final = ctl.finish()
    errlog.close()
    if video is not None: video.close()
    if o.record:
        pickle.dump({'cameras': [(c.eye, c.R, c.f, c.width, c.height) for c in view.cams], 'inject_pick_offset': o.inject_pick_offset, 'steps': stream},
                    open(os.path.join(o.record, f'seed{seed}', 'stream.pkl'), 'wb'))
    rep = env.episode_report()
    pen = {k: float(v['max_depth']) for k, v in rep['penetration_contact_sim'].items()}
    tool_tool = pen.get('tool1-tool2', 0.)
    needle_ring = max(pen.get('needle-ring', 0.), float(rep['needle_ring_penetration_analytic_sim']))
    threaded = rep['first_passed_step'] is not None
    success = success_step is not None and threaded and tool_tool == 0. and needle_ring == 0.
    gates = score_log(final['log'], gt)
    holds_at_end = bool(info.get('v3_predicate_now'))
    ep = {'seed': seed, 'env_kw': env_kw, 'weld_assisted': True, 'success': bool(success), 'predicate_still_true_at_end': holds_at_end, 'predicate_success_step': success_step, 'steps': step,
          'controller_status': cmd['status'], 'failure': cmd['reason'], 'last_stage': cmd['stage'], 'retries': cmd['retries'],
          'target_ring_true': int(env.target_ring_id()), 'threaded_true': threaded, 'first_passed_step': rep['first_passed_step'],
          'pull_done_step': env.v3['pull_done_step'], 'handovers': rep['handovers'], 'tool_tool_depth': tool_tool, 'needle_ring_depth': needle_ring,
          'needle_ring_min_hole_margin': rep['needle_ring_min_hole_margin_sim'], 'min_tool_clearance_sim': rep['tool_clearance_sim']['min'],
          'penetration': pen, 'final_tip_up_deg': rep['final']['tip_up_deg'], 'v3_parts': info.get('v3_parts'), 'stage_first_step': stage_first,
          'gates': gates, 'seconds': time.time() - t0, 'render_s_mean': float(np.mean(render_s)),
          'controller_s_per_step': {'with_images_mean': float(np.mean([d for w, d in ctl_s if w])), 'with_images_max': float(np.max([d for w, d in ctl_s if w])),
                                    'without_images_mean': float(np.mean([d for w, d in ctl_s if not w])), 'n_image_steps': int(sum(w for w, _ in ctl_s)), 'n_steps': len(ctl_s)},
          'perception_s': {k: float(np.mean([v for n, v in final['timing'] if n == k])) for k in {n for n, _ in final['timing']}},
          'sandbox_violations': final['violations'], 'forbidden_modules_loaded': final['forbidden_loaded']}
    view.close(); env.close()
    return jsonable(ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0'); ap.add_argument('--out', required=True); ap.add_argument('--video'); ap.add_argument('--record')
    ap.add_argument('--inject-pick-offset', type=float, default=0.); ap.add_argument('--max-steps', type=int, default=620)
    ap.add_argument('--env-kw', default='{}', help='extra keyword arguments for the env (e.g. the target-ring option)')
    o = ap.parse_args()
    from vantage.rendering.app import start_app
    app = start_app()
    from vantage.scripts._common import parse_seeds
    faulthandler.enable()
    result = {'episodes': []}
    for seed in parse_seeds(o.seeds):
        try:
            ep = run_episode(o, seed, json.loads(o.env_kw))
        except Exception as exc:
            import traceback; traceback.print_exc()
            ep = {'seed': seed, 'success': False, 'error': f'{type(exc).__name__}: {exc}'}
        result['episodes'].append(ep)
        json.dump(result, open(o.out, 'w'), indent=1)
        print(f"RESULT seed {seed}: success={ep.get('success')} stage={ep.get('last_stage')} failure={ep.get('failure')} "
              f"steps={ep.get('steps')} tipup={ep.get('final_tip_up_deg')} {ep.get('error', '')}", flush=True)
    print('DONE', flush=True)
    app.close()


if __name__ == '__main__':
    main()

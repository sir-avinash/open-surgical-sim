"""Generate one WAVE of the toy viewpoint-variation dataset: one episode of each requested task, physics rolled out (oracle, closed loop), then rendered
together in ONE Isaac stage (task clones at grid offsets, K fixed cameras each, all from the same stored trajectories).

usage: python -m vantage generate --ep 0 --tasks peg,bipeg,needlepick,regrasp,pickplace,rings,grape --out DIR [--k 10] [--markers] [--timing-only]
Output per task: DIR/episodes/<task>/ep{ep:03d}.npz (format: vantage/docs/dataset.md, assembler input) and ep{ep:03d}.json (timing, camera log).
`--markers` additionally renders a validation-only copy of the episode (same trajectory, emissive tool-tip markers, every 5th frame; a shorter stride for short episodes, see `config.marker_stride`) to DIR/markers/.
"""
import os, sys, json, time, argparse, tempfile, traceback
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

SEED_BASE = 1000


_SLOT_FILES = []


def gpu_gate(slots=int(os.environ.get('TOY_RENDER_SLOTS', '3')), min_free_mib=int(os.environ.get('TOY_MIN_FREE_MIB', '9500')), settle_s=int(os.environ.get('TOY_GATE_SETTLE_S', '120'))):
    """Cap the number of concurrent render stages and require free GPU memory before one starts (four concurrent renders at ~7 GB each plus other GPU jobs ran out of device memory
    and crashed two waves with 'Out of GPU memory allocating Synthetic Image Data'). Slots are flock files; the mutex serialises the memory check and keeps the next starter waiting while
    this one allocates."""
    import fcntl, subprocess
    mutex = open(os.path.join(tempfile.gettempdir(), 'vantage_gpu_gate_mutex'), 'w')
    fcntl.flock(mutex, fcntl.LOCK_EX)
    got = None
    while got is None:
        for i in range(slots):
            f = open(os.path.join(tempfile.gettempdir(), f'vantage_gpu_slot_{i}'), 'w')
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); got = f; _SLOT_FILES.append(f); break
            except OSError:
                f.close()
        if got is None:
            time.sleep(15); continue
        free = 0
        while True:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]
            free = int(out)
            if free >= min_free_mib: break
            time.sleep(20)
    print(f'gpu gate: slot acquired, {free} MiB free', flush=True)
    time.sleep(settle_s)
    fcntl.flock(mutex, fcntl.LOCK_UN)


def noise_draws(task, T, K, rdraw):
    from vantage.dataset import config as C
    n = C.N_TOOLS[task]
    rng = np.random.default_rng(rdraw['noise_seed'])
    off = rng.uniform(-0.5, 0.5, (n, 6)).astype(np.float32); off[:, 2] = 0   # column 2 is the prismatic insertion joint: no angular noise
    jit = np.clip(rng.normal(0, 0.175, (T, n, 6)), -0.35, 0.35).astype(np.float32); jit[:, :, 2] = 0
    coff = rng.uniform(-0.5, 0.5, (K, 3)).astype(np.float32)
    cjit = np.clip(rng.normal(0, 0.175, (T, K, 3)), -0.35, 0.35).astype(np.float32)
    return off, jit, coff, cjit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ep', type=int, required=True); ap.add_argument('--tasks', default='peg,bipeg,needlepick,regrasp,pickplace,rings,grape')
    ap.add_argument('--out', default=None, help='output directory (default: $VANTAGE_DATA_ROOT/raw, ./data/raw)'); ap.add_argument('--k', type=int, default=10); ap.add_argument('--draw-id', type=int, default=0)
    ap.add_argument('--markers', action='store_true'); ap.add_argument('--timing-only', action='store_true'); ap.add_argument('--physics-only', action='store_true', help='determinism re-run: write world labels + meta only (no render)')
    ap.add_argument('--rt', type=int, default=4); ap.add_argument('--seed-base', type=int, default=SEED_BASE)
    ap.add_argument('--fixes', default='none', help='oracle/harness options (tasks.ALL_FIXES: comma list, `default`, `all` or `none`)'); ap.add_argument('--scene-rules', action='store_true', help='viewpoint rules: all-geometry clearance + needle width; appearance contrast and exposure rejection are always on with this flag')
    ap.add_argument('--contrast-max-tries', type=int, default=None, help='redraws of the appearance allowed by the pixel contrast rule (default config.CONTRAST_MAX_TRIES); a wave that crashed the renderer after many clone rebuilds is repeated with a smaller bound, recorded in the episode meta')
    ap.add_argument('--debug-trunc', type=int, default=0, help='testing only: keep the first N (odd) frames of every rollout')
    a = ap.parse_args()
    if a.out is None:
        from vantage.dataset import config as _C
        a.out = _C.data_path('raw')
    app = None
    if not a.timing_only and not a.physics_only:
        from vantage.rendering.app import start_app
        app = start_app()      # Isaac first: the physics/render modules must be imported after the app (as the record scripts do)
    from vantage.dataset import config as C, randomize as RZ, tasks as TK, cameras as CM
    tasks = a.tasks.split(',')
    wave_t0 = time.time(); timing = {}
    os.makedirs(os.path.join(a.out, 'scratch'), exist_ok=True)   # rigid_strict.run_episode saves an npz into it for failed / seed-0 episodes
    # ---- 1. physics (the oracle is closed loop on the live state; rendering plays no part)
    rolls = {}
    for t in tasks:
        seed = a.seed_base + a.ep
        rdraw = RZ.draw(t, seed, a.draw_id)
        t0 = time.time()
        try:
            ro = TK.run_rollout(t, seed, rdraw, scratch=os.path.join(a.out, 'scratch'), fixes=TK.parse_fixes(a.fixes))
            if a.debug_trunc:
                n = a.debug_trunc; sn = ro.snap
                for k in ('body_q', 'tool', 'grip_state', 'grip_target', 'joints', 'soft'): setattr(sn, k, getattr(sn, k)[:n])
                ro.actions = ro.actions[:(n - 1) // 2]; ro.succ_boundary = ro.succ_boundary[:(n - 1) // 2]
            TK.finalize(ro, scene_rules=a.scene_rules)
        except Exception as e:
            traceback.print_exc(); ro = None
            timing[t] = {'physics_s': time.time() - t0, 'error': f'{type(e).__name__}: {e}'[:300]}
            print(f'[{t}] physics FAILED {timing[t]["error"]}', flush=True); continue
        timing[t] = {'physics_s': round(time.time() - t0, 1), 'actions': len(ro.actions), 'frames': len(ro.snap), 'strict': ro.success_strict, 'ok': ro.ok}
        print(f'[{t}] seed {seed}: actions {len(ro.actions)} frames {len(ro.snap)} strict_success {ro.success_strict} ok {ro.ok} physics {timing[t]["physics_s"]}s', flush=True)
        rolls[t] = ro
    if a.timing_only:
        print(json.dumps(timing)); return
    if a.physics_only:
        for t, ro in rolls.items():
            arr = TK.to_arrays(ro)
            od = os.path.join(a.out, 'episodes', t); os.makedirs(od, exist_ok=True)
            np.savez(os.path.join(od, f'ep{a.ep:03d}.npz'), tool_pose_world=arr['tool_pose_world'], success=arr['success'], action_exec=arr['action_exec'],
                     meta_json=np.array(json.dumps(dict(task=t, success_strict=bool(ro.success_strict), success_first_t=arr['success_first_t'], seed=ro.seed, actions=len(ro.actions), friction=ro.rdraw['physics'], meta=ro.meta), default=float)))
        print('physics-only done', json.dumps(timing)); return
    # ---- 2. cameras (fixed per stream; fitted to the whole-episode tracked points)
    cams = {}
    for t, ro in rolls.items():
        seed = ro.seed
        cams[t], clog = CM.sample_cameras(ro.points_flat, ro.az0, seed, k=a.k, max_tries=(800 if a.scene_rules else 200), obstacles=ro.obstacles, geom=ro.geom, targets=ro.view_targets, needle=ro.needle_T, task=t, ball=ro.ball)
        timing[t]['camera_rejections'] = len(clog); ro.camera_log = clog
    # ---- 3. render all clones in one stage
    from vantage.dataset import render as RD
    gpu_gate()
    hub = RD.Hub(tex_dir=os.path.join(a.out, 'scratch', 'tex'))
    dome = RZ.dome_scale(a.ep); hub.set_dome(dome)
    split = C.split_of(a.ep)
    clones = []
    for i, (t, ro) in enumerate(rolls.items()):
        t0 = time.time()
        c = hub.add_clone(i, ro, ro.rdraw, cams[t], depth=(split == 2), seg=False)
        timing[t]['clone_build_s'] = round(time.time() - t0, 1); clones.append(c)
    if a.scene_rules:
        t0 = time.time(); exp = hub.enforce_exposure(clones, log=lambda m: print(m, flush=True))
        for c in clones:
            timing[c.task]['exposure'] = exp[c.idx]; timing[c.task]['appearance_attempts'] = len(c.attempts)
        print(f'exposure rule {time.time() - t0:.0f}s', flush=True)
        # the key light is final after the exposure rule, so the contrast probe judges the light the frames are rendered with
        def rebuild(c, attempt, hist):
            hub.remove(c); c.ro.rdraw['appearance_attempt'] = attempt
            return hub.add_clone(c.idx, c.ro, c.rdraw, c.cams, depth=(split == 2), seg=False, attempt=attempt, history=hist)
        t0 = time.time(); clones, crec = hub.enforce_contrast(clones, rebuild, log=lambda m: print(m, flush=True), max_tries=a.contrast_max_tries)
        for c in clones:
            timing[c.task]['contrast_attempts'] = len(crec[c.idx]['attempts']); timing[c.task]['contrast_accepted'] = crec[c.idx]['accepted']
        print(f'contrast rule {time.time() - t0:.0f}s', flush=True)
        for c in clones:
            if c.task == 'rings':        # the red target ball must stay visible in every rendered camera: replace the cameras that lose it (ring walls, tray, arms)
                ro_ = c.ro
                geomkw = dict(obstacles=ro_.obstacles, geom=ro_.geom, targets=ro_.view_targets, needle=ro_.needle_T, ball=ro_.ball)
                timing[c.task]['ball_probe'] = hub.enforce_ball(c, lambda k, rnd, ro_=ro_, c=c, geomkw=geomkw: CM.resample_camera(ro_.points_flat, ro_.az0, ro_.seed, c.cams, k, rnd, task=c.task, **geomkw), log=lambda m: print(m, flush=True))
    t0 = time.time()
    out = hub.render(clones, rt_subframes=a.rt, progress=lambda t, T: print(f'  render frame {t}/{T}', flush=True) if t % 100 == 0 else None)
    render_s = time.time() - t0
    for c in clones:
        timing[c.task]['usd_camera_drift_max'] = RD.usd_camera_drift(c)
    nfr = sum(len(c.ro.snap) * len(c.cams) for c in clones)
    print(f'render {render_s:.0f}s for {nfr} images ({nfr / render_s:.1f} img/s)', flush=True)
    # ---- 4. write episodes
    for c in clones:
        t, ro = c.task, c.ro
        arr = TK.to_arrays(ro); T = len(ro.snap); K = len(c.cams)
        Kc = np.stack([CM.labels_for(cam)[0] for cam in c.cams]); Tc = np.stack([CM.labels_for(cam)[1] for cam in c.cams])
        desc = np.stack([CM.descriptor_row(cam, ro.az0) for cam in c.cams])
        held = np.array([cam['heldout'] for cam in c.cams])
        jac = TK.compute_jac(t, ro.te, ro.snap)
        off, jit, coff, cjit = noise_draws(t, T, K, ro.rdraw)
        meta = dict(task=t, task_id=C.TASK_ID[t], seed=ro.seed, scale=5.0, causality_flag=C.CAUSALITY[t], oracle=C.ORACLE[t], success_strict=bool(ro.success_strict), target_ring=ro.meta.get('target_ring', -1),
                    success_first_t=arr['success_first_t'], split=split,
                    rand=dict(ro.rdraw, dome_scale=dome, camera_descriptors=[dict(zip(['az_abs', 'el', 'dist_mm', 'vfov', 'az_rel', 'heldout'], map(float, d)), box_frac=float(cm['box_frac']), ndc_edge=float(cm['ndc_edge']), backoff=float(cm['backoff']), unit=cm['unit'], needle_px=cm.get('needle_px'), ball_frac=cm.get('ball_frac'), stratum_fallback=cm.get('stratum_fallback'), eye_clear=cm.get('eye_clear'), seg_clear=cm.get('seg_clear'), chain_clear=float(cm['chain_clear'])) for d, cm in zip(desc, c.cams)],
                              surface=c.surface, recolored=c.recolored, appearance_realised=c.appearance, appearance_attempts=c.attempts, contrast_rule=getattr(c, 'contrast', None), recolor_adjusted=c.recolor_adjusted, texture=c.tex, roles=c.roles, light_pos_world_sim=c.light_pos.tolist(), az_ref_deg=ro.az0),
                    meta=dict(ro.meta, physics_ok=bool(ro.ok), timing=timing[t], camera_rejections=ro.camera_log, wave_ep=a.ep))
        d = dict(pixels=out[c.idx]['rgb'], tool_pose_world=arr['tool_pose_world'], gripper_state=arr['gripper_state'], gripper_target=arr['gripper_target'],
                 success=arr['success'], action_exec=arr['action_exec'], tool_joints=arr['tool_joints'], tool_jac=jac,
                 cam_intrinsics=Kc, cam_world_from_cam=Tc, cam_descriptor=desc, cam_heldout=held,
                 noise_joint_offset=off, noise_joint_jitter=jit, noise_cam_offset=coff, noise_cam_jitter=cjit, meta_json=np.array(json.dumps(meta, default=float)))
        if 'depth' in out[c.idx]:
            from vantage.rendering import presentation as look
            from scipy.spatial.transform import Rotation
            model = ro.te.robot.model; com = model.body_com.numpy()
            objs = sorted(set(look._flatten(getattr(ro.te, 'needle_bodies', {}))) | set(look._flatten(getattr(ro.te, 'object_bodies', {}))) | set(look._flatten(getattr(ro.te, 'block_bodies', {}))))
            if t == 'rings': objs = sorted(set(look._flatten(ro.te.source_bodies.get(13, {}))))
            P = []
            if t == 'grape':
                P = [np.stack([g.astype(float).mean(0), f.astype(float).mean(0)]) / 5.0 * 1000. for g, f in ro.snap.soft]; names = ['grape_centroid', 'flap_centroid']
            else:
                for q in ro.snap.body_q:
                    qo = q[objs].astype(float)
                    P.append((qo[:, :3] + Rotation.from_quat(qo[:, 3:]).apply(com[objs])) / 5.0 * 1000.)
                names = [model.body_label[b] for b in objs]
            d.update(depth=out[c.idx]['depth'], obj_pos_world=np.array(P), obj_names=np.array(names))
        outdir = os.path.join(a.out, 'episodes', t); os.makedirs(outdir, exist_ok=True)
        fn = os.path.join(outdir, f'ep{a.ep:03d}.npz')
        np.savez(fn + '.tmp.npz', **d); os.replace(fn + '.tmp.npz', fn)
        timing[t]['npz_bytes'] = os.path.getsize(fn)
        json.dump(dict(timing=timing[t], meta=meta), open(os.path.join(outdir, f'ep{a.ep:03d}.json'), 'w'), indent=1, default=float)
    timing['_wave'] = dict(total_s=round(time.time() - wave_t0, 1), render_s=round(render_s, 1), images=nfr, dome_scale=dome)
    json.dump(timing, open(os.path.join(a.out, f'timing_ep{a.ep:03d}.json'), 'w'), indent=1)
    # ---- 5. optional validation-only marker render of the same trajectories
    try:
      if a.markers:
        for c in clones: hub.remove(c)
        mclones = []
        for i, (t, ro) in enumerate(rolls.items()):
            mc = hub.add_clone(i, ro, ro.rdraw, cams[t], markers=True, seg=True); mclones.append(mc)
        sel = {}
        for mc in mclones:
            full = len(mc.ro.snap)
            sel[mc.idx] = list(range(0, full, C.marker_stride(full)))
        import omni.replicator.core as rep
        res = {mc.idx: np.zeros((len(mc.cams), len(sel[mc.idx]), C.IMG, C.IMG, 3), np.uint8) for mc in mclones}
        segs = {mc.idx: np.zeros((len(mc.cams), len(sel[mc.idx]), C.IMG, C.IMG), np.int16) for mc in mclones}
        Tmax = max(len(v) for v in sel.values())
        for j in range(Tmax):
            act = [mc for mc in mclones if j < len(sel[mc.idx])]
            for mc in act: hub.sync(mc, sel[mc.idx][j])
            rep.orchestrator.step(rt_subframes=a.rt, delta_time=0., pause_timeline=False)
            rep.orchestrator.step(rt_subframes=a.rt, delta_time=0., pause_timeline=False)
            for mc in act:
                for k, an in enumerate(mc.ann):
                    res[mc.idx][k, j] = np.asarray(an['rgb'].get_data())[..., :3]
                    segs[mc.idx][k, j] = RD.seg_to_source_ids(mc, an['seg'].get_data())
        mdir = os.path.join(a.out, 'markers'); os.makedirs(mdir, exist_ok=True)
        for mc in mclones:
            np.savez(os.path.join(mdir, f'{mc.task}_ep{a.ep:03d}.npz'), pixels=res[mc.idx], seg=segs[mc.idx], seg_ids=json.dumps(mc.view.camera.objects), frames=np.array(sel[mc.idx]), cam_intrinsics=np.stack([CM.labels_for(cm)[0] for cm in mc.cams]),
                     cam_world_from_cam=np.stack([CM.labels_for(cm)[1] for cm in mc.cams]), instrument_ids=np.array(RD.instrument_ids(mc)), recolor_ids=np.array(sorted(mc.recolor_ids), np.int64), recolor_roles=np.array([mc.recolor_ids[i] for i in sorted(mc.recolor_ids)] or ['none']), ball_world_sim=(np.asarray(mc.ro.te.goal, float) if mc.task == 'rings' else np.zeros(3)), tool_pose_world=np.stack(mc.ro.snap.tool)[sel[mc.idx]], marker_fwd_sim=np.array(RD.MARKER_FWD))
    except Exception:
        traceback.print_exc(); print('MARKER PASS FAILED', flush=True)
    print(json.dumps(timing['_wave']), flush=True)
    app.close()


if __name__ == '__main__':
    main()

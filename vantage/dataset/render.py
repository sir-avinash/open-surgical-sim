"""One Isaac stage holding up to seven task clones (grid-offset roots), K fixed cameras per clone, all rendered from the clones' stored physics snapshots.

Physics owns nothing here: a clone is the task's own view class (built with the registered body/shape registration and soft meshes) driven from
the rollout's per-frame body_q (and grape / flap particle positions). The task view's own single camera is replaced by a no-op camera, the K dataset
cameras are plain USD cameras under the clone root, and one `rep.orchestrator.step` renders every enabled camera of every clone for that frame index.
presentation.py is used through its functions (`sample_surface`, `apply_materials`, `_bind_pbr` hook, `tool_bodies`); it is not modified.
"""
import contextlib, os
import numpy as np
from types import SimpleNamespace
from . import config as C
from . import cameras as CM

SPACING = 80.0
GROUND_HALF = 25.0
KEY_BASE = 6.4e4          # key light power at L = 2 scene units (reference: presentation headlight 1.6e4 x gain 4)
KEY_L = 2.5
DOME_BASE = 60.0
APERTURE = 20.955
MARKER_FWD = 0.016      # validation markers sit this far (sim, 3.2 mm real) ahead of the tool-tip origin along the jaw axis (tip frame +z). Offsets of 5.5 and 8 mm were tried (docs/dataset.md, G1): they removed the occlusion bias but did not improve the worst camera


class _T:
    def __init__(self): self.m = None
    def Set(self, m): self.m = m
    def Get(self): return self.m


class NoCam:
    """Stand-in for IsaacEcmCamera used by the task views while they are built (the dataset cameras are the hub's)."""
    def __init__(self, stage, path=None, width=256, height=256, **kw):
        self.transform = _T(); self.objects = {}
    def register_object(self, prim, i): self.objects[str(prim.GetPath())] = int(i)
    def set_pose(self, *a): pass
    def close(self): pass
    def capture(self): raise RuntimeError('no-op camera')


@contextlib.contextmanager
def patched_camera():
    import surgical_sim.rendering.isaac_camera as ic
    orig = ic.IsaacEcmCamera
    ic.IsaacEcmCamera = NoCam
    try:
        yield
    finally:
        ic.IsaacEcmCamera = orig


class FakeState:
    def __init__(self, q): self._q = q
    @property
    def body_q(self): return SimpleNamespace(numpy=lambda: self._q)


def make_view(task, env, stage, root, clone_i):
    from surgical_sim.rendering import factory
    kw = dict(width=C.IMG, height=C.IMG)
    extra = {}
    with patched_camera():
        if task in ('peg', 'bipeg'):
            from surgical_sim.rendering.main_psm_external import MainPegTransferView
            v = MainPegTransferView(env, stage, root=root, **kw)
        elif task == 'needlepick':
            from vantage.rendering.needle_pick_centre_view import NeedlePickCentreView
            v = NeedlePickCentreView(env, stage, root=root, **kw)
        elif task == 'regrasp':
            from vantage.tasks.needle_regrasp_blunt_tipup import NeedleRegraspBluntTipUpView
            v = NeedleRegraspBluntTipUpView(env, stage, root=root, **kw)
        elif task == 'pickplace':
            from surgical_sim.rendering.dev_pick_and_place import DevPickAndPlaceView
            v = DevPickAndPlaceView(env, stage, root=root, **kw)
        elif task == 'rings':
            from vantage.tasks.needle_rings_regrasp import NeedleRingsRegraspView
            v = NeedleRingsRegraspView(env, stage, root=root, **kw)
        elif task == 'grape':
            from vantage.rendering.grape_peel_view import GrapeView, GrapeSkin, FlapSlab
            grape = GrapeSkin(stage, f'/Clone{clone_i}/Grape', env); flap = FlapSlab(stage, f'/Clone{clone_i}/Flap', env)
            v = GrapeView(env, stage, root=root, grape=grape, flap=flap, **kw)
        else:
            raise ValueError(task)
    return v


def _hsv_to_rgb(h, s, v):
    import colorsys
    return colorsys.hsv_to_rgb(h % 1., min(max(s, 0), 1), min(max(v, 0), 1))


def texture_png(path, kind, base_rgb, strength, seed):
    """Tileable 256x256 RGB texture: pattern p in [-1,1] modulates the base colour (plus a small additive term so dark surfaces still show it)."""
    import cv2
    rng = np.random.default_rng(seed)
    n = 256
    if kind == 'checker':
        cell = 32
        yy, xx = np.mgrid[0:n, 0:n]
        p = (((xx // cell) + (yy // cell)) % 2).astype(np.float32) * 2 - 1
    else:
        g = rng.normal(size=(16, 16)).astype(np.float32)
        p = cv2.resize(np.tile(g, (2, 2)), (n * 2, n * 2), interpolation=cv2.INTER_CUBIC)[:n, :n]
        p = np.clip(p / 2.0, -1, 1)
    base = np.asarray(base_rgb, np.float32)[None, None, :]
    img = base * (1 + strength * p[..., None]) + 0.03 * strength * np.clip(p[..., None], 0, 1)
    cv2.imwrite(path, cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def bind_texture(stage, prim, mat_path, png, roughness):
    from pxr import UsdShade, Sdf
    m = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, mat_path + '/Surface'); sh.CreateIdAttr('UsdPreviewSurface')
    st = UsdShade.Shader.Define(stage, mat_path + '/st'); st.CreateIdAttr('UsdPrimvarReader_float2'); st.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    st.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    tx = UsdShade.Shader.Define(stage, mat_path + '/tex'); tx.CreateIdAttr('UsdUVTexture')
    tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(png)
    tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), 'result')
    tx.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat'); tx.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    tx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness)); sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    sh.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(m, UsdShade.Tokens.strongerThanDescendants)


def _lum(rgb):
    return float(np.asarray(rgb, float) @ np.array([.2126, .7152, .0722]))       # albedo is linear in UsdPreviewSurface


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def card_p95(rgb_u8, u, v, rpx, min_pixels=30):
    """95th percentile of the linear luminance on the reference card's disc (centre (u, v) px, radius 0.8 * rpx) of an 8-bit sRGB image; None when the
    card is too small or not in the frame (fewer than `min_pixels` pixels)."""
    yy, xx = np.mgrid[0:rgb_u8.shape[0], 0:rgb_u8.shape[1]]
    disc = (xx + .5 - u) ** 2 + (yy + .5 - v) ** 2 <= (0.8 * rpx) ** 2
    if disc.sum() < min_pixels:
        return None
    im = np.asarray(rgb_u8)[..., :3].astype(float) / 255.
    return float(np.percentile(srgb_to_linear(im[disc]) @ np.array([.2126, .7152, .0722]), 95))


def exposure_needs_redraw(measured, minimum=None):
    """The exposure rule: a clone whose card p95 is below `minimum` (default EXPOSURE_MIN_CARD) gets a new key light; a clone that saw no card (inf) passes."""
    return not (measured >= (C.EXPOSURE_MIN_CARD if minimum is None else minimum))


def contrast_ok(table_rgb, obj_rgb):
    """Appearance rule: albedo luminance ratio (Y+0.01) >= CONTRAST_MIN_RATIO, or hue difference >= CONTRAST_MIN_HUE_DEG when both colours are saturated (>= 0.2)."""
    import colorsys
    yt, yo = _lum(table_rgb), _lum(obj_rgb)
    if (max(yt, yo) + .01) / (min(yt, yo) + .01) >= C.CONTRAST_MIN_RATIO:
        return True
    ht, st_, _ = colorsys.rgb_to_hsv(*table_rgb); ho, so, _ = colorsys.rgb_to_hsv(*obj_rgb)
    return bool(st_ >= .2 and so >= .2 and abs((ho - ht + .5) % 1. - .5) * 360. >= C.CONTRAST_MIN_HUE_DEG)


def solve_contrast(table_rgb, h, s_, v):
    """Keep the drawn hue and saturation; move the value (up first, then down, then the complementary hue) until contrast_ok. Returns (rgb, adjusted?)."""
    rgb = _hsv_to_rgb(h, s_, v)
    if contrast_ok(table_rgb, rgb):
        return rgb, False
    for hh in (h, h + .5):
        for vv in list(np.linspace(v, 1., 12)) + list(np.linspace(v, .02, 12)):
            rgb = _hsv_to_rgb(hh, s_, vv)
            if contrast_ok(table_rgb, rgb):
                return rgb, True
    return _hsv_to_rgb(h, s_, v), True


def object_albedos(stage, view):
    """{source id: linear RGB} of every registered object prim (table 0/2 and tools 1 excluded) read from its bound UsdPreviewSurface (or displayColor)."""
    from pxr import UsdShade, UsdGeom, Usd
    out = {}
    for path, oid in view.camera.objects.items():
        if oid in (0, 1, 2):
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        col = None
        for p in Usd.PrimRange(prim):
            if not p.IsA(UsdGeom.Gprim):
                continue
            mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            if mat:
                sh = UsdShade.Shader.Get(stage, str(mat.GetPath()) + '/Surface')
                inp = sh.GetInput('diffuseColor') if sh else None
                if inp is not None and inp.Get() is not None:
                    col = tuple(float(x) for x in inp.Get()); break
            dc = UsdGeom.Gprim(p).GetDisplayColorAttr().Get()
            if dc:
                col = tuple(float(x) for x in dc[0]); break
        if col is not None:
            out.setdefault(int(oid), []).append(col)
    return {k: np.mean(v, axis=0).tolist() for k, v in out.items()}


class Clone:
    pass


def _source_id_of_shape(c, material_path):
    """Source id (registered id of the body prim) of the shape a presentation material path refers to (`.../{role}_{shape index}`); -1 when it is not registered."""
    import re
    m = re.search(r'_(\d+)$', material_path)
    if not m: return -1
    prim = c.view.scene.shape_paths.get(int(m.group(1)))
    reg = c.view.camera.objects; hit = [r for r in reg if prim is not None and (str(prim) == r or str(prim).startswith(r + '/'))]
    return int(reg[max(hit, key=len)]) if hit else -1


def neighbour_ids_of(c, oid):
    """Ids an object is judged against (see `contrast.neighbour_set`): the static scene, the table / board (0, 2, unregistered) and the recoloured roles, whose colours the appearance
    draw can change. Recoloured ids of the same role share one colour and are not neighbours of each other; the target ball is judged against every non-instrument neighbour (None)."""
    from . import contrast as CT
    if c.task == 'rings' and int(oid) == C.RINGS_BALL_ID:
        return None
    return CT.neighbour_set(oid, getattr(c, 'recolor_ids', {}))


def instrument_ids(c):
    """Source ids of the instruments (PSM arms and the scope arm) of a clone: the registered body paths whose Newton label starts with psm / psm2 / ecm, plus id 1.
    In the two-arm tasks the second arm carries its own id (4 in BiPeg / Regrasp / Rings; the scope arm is 5 in Rings), so the id alone does not say it is a tool."""
    import re
    labels = list(c.ro.te.robot.model.body_label); out = {1}
    for path, oid in c.view.camera.objects.items():
        m = re.search(r'body_(\d+)$', path)
        if m and int(m.group(1)) < len(labels) and labels[int(m.group(1))].split('/')[0] in ('psm', 'psm2', 'ecm'):
            out.add(int(oid))
    return sorted(out)


def critical_object_ids(c):
    from . import contrast as CT
    return CT.critical_ids(c.view.camera.objects.values(), instrument_ids(c))


class Hub:
    def __init__(self, tex_dir=None):
        tex_dir = tex_dir or os.path.join(C.scratch_dir(), 'vantage_tex')
        import omni.usd
        from pxr import UsdGeom, UsdLux
        self.stage = omni.usd.get_context().get_stage()
        self.tex_dir = tex_dir; os.makedirs(tex_dir, exist_ok=True)
        self.dome = UsdLux.DomeLight(self.stage.GetPrimAtPath('/RolloutLight'))
        self.clones = []

    def set_dome(self, scale):
        self.dome.GetIntensityAttr().Set(DOME_BASE * scale)

    # ---------------------------------------------------------------- clone construction
    def add_clone(self, idx, ro, rdraw, cams, *, depth=False, seg=False, markers=False, attempt=None, history=None):
        from pxr import UsdGeom, UsdLux, Gf
        import omni.replicator.core as rep
        from vantage.rendering import presentation as look
        stage = self.stage
        c = Clone(); c.idx, c.ro, c.rdraw, c.cams, c.task = idx, ro, rdraw, cams, ro.task
        c.root = f'/Clone{idx}'
        env = ro.te
        attempt = int(rdraw.get('appearance_attempt', 0)) if attempt is None else int(attempt)      # the marker pass rebuilds the accepted appearance
        c.attempts = list(history or [])
        ap = dict(rdraw['appearance']) if attempt == 0 else self._redraw_appearance(rdraw, attempt)
        xf = UsdGeom.Xform.Define(stage, c.root); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(idx * SPACING, 0, 0))
        c.view = make_view(ro.task, ro.te, stage, c.root + '/S', idx)
        surface = look.sample_surface(ap['surface_kind'], ap['surface_seed'])
        c.surface = surface
        orig_bind = look._bind_pbr
        recolored = {}; adjusted = {}; recolored_ids = {}
        def bind(stage_, prim, path, color, metallic, roughness, specular=None, emissive=None, _ap=ap, _surface=surface):
            role = path.rsplit('/', 1)[-1].rsplit('_', 1)[0]
            if role in ('piece', 'peg', 'tray', 'board', 'gauze'):
                recolored_ids[_source_id_of_shape(c, path)] = role
                import colorsys
                v0 = max(colorsys.rgb_to_hsv(*color)[2], 0.12)
                hue = _ap['obj_hue'] + (0.06 if role in ('peg', 'board') else 0.)
                sat = _ap['obj_sat'] * (0.7 if role in ('tray', 'board') else 1.)
                color, adj = solve_contrast(_surface['color'], hue, sat, v0 * _ap['obj_value_gain'])
                recolored[role] = [float(x) for x in color]; adjusted[role] = bool(adj)
            return orig_bind(stage_, prim, path, color, metallic, roughness, specular=specular, emissive=emissive)
        look._bind_pbr = bind
        try:
            c.roles = look.apply_materials(c.view, env, surface)
            getattr(c.view, 'post_materials', lambda s: None)(surface)
        finally:
            look._bind_pbr = orig_bind
        c.recolored, c.recolor_adjusted = recolored, adjusted
        c.recolor_ids = {i: r for i, r in recolored_ids.items() if i >= 0}       # id -> role of every recoloured shape
        alb = object_albedos(stage, c.view)
        c.attempts.append(dict(attempt=attempt, surface_kind=ap['surface_kind'], surface_seed=ap['surface_seed'], table_rgb=[float(x) for x in surface['color']],
                               object_albedo={int(k): [round(float(x), 3) for x in v] for k, v in alb.items()}, recolor_adjusted=adjusted))
        c.appearance = ap
        c.tex = self._ground_and_texture(c, ap, surface)
        if ro.task == 'grape' and ap['grape_hue_shift'] != 0:
            self._grape_tint(c, ap['grape_hue_shift'])
        # key light (per clone), fixed in the task frame around the work centre
        centre = np.asarray(ro.work_centre, float)
        az, el = np.radians(rdraw['light']['key_azimuth_deg']), np.radians(rdraw['light']['key_elevation_deg'])
        pos = centre + KEY_L * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        li = UsdLux.SphereLight.Define(stage, c.root + '/Key'); li.CreateRadiusAttr(0.3)
        li.CreateIntensityAttr(KEY_BASE * (KEY_L / 2.) ** 2 * rdraw['light']['key_intensity_scale']); li.CreateColorAttr(tuple(rdraw['light']['key_rgb']))
        UsdGeom.Xformable(li).AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.light_pos = pos
        self.add_exposure_card(c)
        # cameras
        c.products, c.ann = [], []
        c.cam_paths = []
        for k, cam in enumerate(cams):
            path = f'{c.root}/Cam{k}'
            cp = UsdGeom.Camera.Define(stage, path); cp.ClearXformOpOrder(); op = cp.AddTransformOp()
            cp.CreateProjectionAttr('perspective'); cp.CreateVerticalApertureAttr(APERTURE); cp.CreateHorizontalApertureAttr(APERTURE)
            cp.CreateFocalLengthAttr(APERTURE / (2 * np.tan(np.radians(cam['vfov_deg']) / 2))); cp.CreateClippingRangeAttr((0.1, 20.))
            R = cam['R_wc']; usd = np.eye(4); usd[:3, 0] = R[:, 0]; usd[:3, 1] = -R[:, 1]; usd[:3, 2] = -R[:, 2]; usd[:3, 3] = cam['eye']
            op.Set(Gf.Matrix4d(usd.T.tolist()))
            prod = rep.create.render_product(path, (C.IMG, C.IMG))
            an = {'rgb': rep.AnnotatorRegistry.get_annotator('rgb')}
            if depth: an['depth'] = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
            if seg: an['seg'] = rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast')
            for a in an.values(): a.attach(prod)
            c.products.append(prod); c.ann.append(an); c.cam_paths.append(path)
        c.markers = []
        if markers:
            from pxr import UsdShade, Sdf
            for a in range(len(ro.snap.tool[0])):
                sp = UsdGeom.Sphere.Define(stage, f'{c.root}/Marker{a}'); sp.CreateRadiusAttr(0.012)
                m = UsdShade.Material.Define(stage, f'{c.root}/MarkerMat{a}')
                sh = UsdShade.Shader.Define(stage, f'{c.root}/MarkerMat{a}/S'); sh.CreateIdAttr('UsdPreviewSurface')
                sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set((0., 1., 0.)); sh.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set((0., 30., 0.))
                sh.CreateOutput('surface', Sdf.ValueTypeNames.Token); m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
                UsdShade.MaterialBindingAPI.Apply(sp.GetPrim()).Bind(m)
                c.markers.append(sp.AddTranslateOp())
        self.clones.append(c)
        return c

    def _redraw_appearance(self, rdraw, attempt):
        """Appearance sub-draw `attempt` (same distributions as randomize.draw, separate RNG stream) used when a fixed-colour object is too close to the sampled table."""
        from . import randomize as RZ
        rng = np.random.default_rng([RZ.RAND_SALT, 4242, int(rdraw['seed']), int(rdraw['draw_id']), int(attempt)])
        ap = dict(rdraw['appearance'])
        ap['surface_kind'] = C.SURFACE_KINDS[int(rng.integers(len(C.SURFACE_KINDS)))]; ap['surface_seed'] = int(rng.integers(1 << 30))
        ap['obj_hue'] = float(rng.uniform(*C.OBJ_HUE)); ap['obj_sat'] = float(rng.uniform(*C.OBJ_SAT)); ap['obj_value_gain'] = float(rng.uniform(0.85, 1.15))
        return ap

    # ---------------------------------------------------------------- pixel contrast rule (V2 at generation time)
    def attach_seg(self, c):
        import omni.replicator.core as rep
        for an, prod in zip(c.ann, c.products):
            if 'seg' not in an:
                an['seg'] = rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast'); an['seg'].attach(prod)

    def detach_seg(self, c):
        for an, prod in zip(c.ann, c.products):
            if 'seg' in an:
                try: an['seg'].detach(prod)
                except Exception: pass
                del an['seg']

    def contrast_probe(self, clones, frames=None):
        """Probe render with instance ids: for every clone, camera and probe frame, the pixel contrast of each critical object against its neighbours (`dataset.contrast`).
        Returns {idx: {object id: [samples]}} (None entries: not measurable in that view)."""
        import omni.replicator.core as rep
        from . import contrast as CT
        for c in clones: self.attach_seg(c)
        res = {c.idx: {} for c in clones}
        nfr = C.PIX_PROBE_FRAMES if frames is None else frames
        for j in range(nfr):
            for c in clones: self.sync(c, int(round(j * (len(c.ro.snap) - 1) / max(nfr - 1, 1))))
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
            for c in clones:
                ids = critical_object_ids(c); tools = instrument_ids(c)
                for k, an in enumerate(c.ann):
                    rgb = np.asarray(an['rgb'].get_data())[..., :3]
                    seg = seg_to_source_ids(c, an['seg'].get_data())
                    for oid in ids:
                        res[c.idx].setdefault(oid, []).append(CT.object_contrast(rgb, seg, oid, tool_ids=tools, neighbour_ids=neighbour_ids_of(c, oid)))
        for c in clones: self.detach_seg(c)
        return res

    def enforce_contrast(self, clones, rebuild, log=print, max_tries=None):
        """Rejection rule on rendered pixels: a clone is accepted when every critical object passes the pixel contrast against its actual neighbours in at least
        C.PIX_PROBE_PASS of its measurable samples; otherwise the clone is rebuilt with appearance sub-draw `attempt` (table surface, recoloured roles; deterministic from the seed),
        up to C.CONTRAST_MAX_TRIES redraws. `rebuild(old_clone, attempt, history)` returns the new clone. Returns (clones, {idx: record})."""
        from . import contrast as CT
        max_tries = C.CONTRAST_MAX_TRIES if max_tries is None else int(max_tries)
        rec = {c.idx: dict(attempts=[], accepted=False, max_tries=max_tries) for c in clones}
        clones = list(clones)
        for attempt in range(max_tries + 1):
            todo = [c for c in clones if not rec[c.idx]['accepted']]
            if not todo: break
            res = self.contrast_probe(todo)
            failing = []
            for c in todo:
                per = {int(o): CT.contrast_summary(v) for o, v in res[c.idx].items()}
                why = {int(o): sorted({g for s_ in v if s_ is not None and not s_['ok'] for g, x in s_.get('groups', {}).items() if not x[2]}) for o, v in res[c.idx].items()}
                bad = {o: s['ok_frac'] for o, s in per.items() if s['ok_frac'] is not None and s['ok_frac'] < C.PIX_PROBE_PASS}
                rec[c.idx]['attempts'].append(dict(attempt=attempt, objects=per, failing=bad, failing_neighbours={o: why[o] for o in bad}, surface_kind=c.appearance['surface_kind']))
                if not bad: rec[c.idx]['accepted'] = True
                else: failing.append(c)
            log(f'  contrast attempt {attempt}: ' + ', '.join(f'{c.task}={"ok" if rec[c.idx]["accepted"] else sorted(rec[c.idx]["attempts"][-1]["failing"])}' for c in todo))
            if attempt == max_tries: break
            for c in failing:
                new = rebuild(c, attempt + 1, c.attempts)
                clones[clones.index(c)] = new
        for c in clones:
            c.contrast = rec[c.idx]
            c.attempts[-1]['contrast_probe'] = rec[c.idx]['attempts'][-1] if rec[c.idx]['attempts'] else None
        return clones, rec

    # ---------------------------------------------------------------- target ball (NeedleRings): rendered visibility per camera
    def ball_probe(self, c, nframes=3):
        """Per camera, the fraction of probe frames in which the red target ball is visible in the rendered instance ids: mask >= max(BALL_MIN_PX, BALL_PIX_FRAC x projected disc area)."""
        import omni.replicator.core as rep
        self.attach_seg(c)
        T = len(c.ro.snap); ball = np.asarray(c.ro.te.goal, float)
        vis = np.zeros((len(c.cams), nframes))
        for j in range(nframes):
            self.sync(c, int(round(j * (T - 1) / max(nframes - 1, 1))))
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
            for k, an in enumerate(c.ann):
                seg = seg_to_source_ids(c, an['seg'].get_data())
                uv, z = CM.project_cv(ball[None], c.cams[k]['eye'], c.cams[k]['R_wc'], c.cams[k]['f_px'])
                expected = np.pi * (c.cams[k]['f_px'] * C.BALL_RADIUS_SIM / max(float(z[0]), 1e-6)) ** 2
                vis[k, j] = float(int((seg == C.RINGS_BALL_ID).sum()) >= max(C.BALL_MIN_PX, C.BALL_PIX_FRAC * expected))
        self.detach_seg(c)
        return vis.mean(1)

    def set_camera(self, c, k, cam):
        """Replace camera k of a clone in place (same render product, new pose and focal length)."""
        from pxr import UsdGeom, Gf
        prim = self.stage.GetPrimAtPath(c.cam_paths[k]); cp = UsdGeom.Camera(prim)
        cp.GetFocalLengthAttr().Set(APERTURE / (2 * np.tan(np.radians(cam['vfov_deg']) / 2)))
        R = cam['R_wc']; usd = np.eye(4); usd[:3, 0] = R[:, 0]; usd[:3, 1] = -R[:, 1]; usd[:3, 2] = -R[:, 2]; usd[:3, 3] = cam['eye']
        UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(Gf.Matrix4d(usd.T.tolist()))
        c.cams[k] = cam

    def enforce_ball(self, c, resample, log=print, rounds=6):
        """Rejection rule for the target ball: cameras whose rendered view shows the ball in fewer than C.BALL_VISIBLE_MIN of the probe frames are replaced by `resample(slot, round)`
        (a camera dict or None) and probed again, at most `rounds` times. Returns {round: [(slot, visible fraction before, replaced)]}."""
        rec = {}
        for rnd in range(rounds + 1):
            frac = self.ball_probe(c)
            bad = [k for k in range(len(c.cams)) if frac[k] < C.BALL_VISIBLE_MIN]
            rec[rnd] = dict(fractions=[float(f) for f in frac], bad=bad)
            log(f'  ball probe {rnd}: cameras below {C.BALL_VISIBLE_MIN}: {bad}')
            if not bad or rnd == rounds:
                break
            for k in bad:
                new = resample(k, rnd + 1)
                rec[rnd].setdefault('replaced', {})[k] = new is not None
                if new is not None:
                    self.set_camera(c, k, new)
        return rec

    # ---------------------------------------------------------------- exposure rule 
    CARD_ALBEDO = 0.5
    CARD_R = 0.15
    CARD_UP = 0.35

    def add_exposure_card(self, c):
        """Invisible diffuse reference sphere (albedo 0.5) floating above the work centre; it is made visible only during the exposure probe, so it never appears in a dataset frame."""
        from pxr import UsdGeom, UsdShade, Sdf, Gf
        sp = UsdGeom.Sphere.Define(self.stage, f'{c.root}/ExposureCard'); sp.CreateRadiusAttr(self.CARD_R)
        UsdGeom.Xformable(sp).AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(c.ro.work_centre, float) + [0, 0, self.CARD_UP])))
        m = UsdShade.Material.Define(self.stage, f'{c.root}/ExposureCardMat'); sh = UsdShade.Shader.Define(self.stage, f'{c.root}/ExposureCardMat/S'); sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set((self.CARD_ALBEDO,) * 3); sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0); sh.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.)); sh.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
        sh.CreateOutput('surface', Sdf.ValueTypeNames.Token); m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(sp.GetPrim()).Bind(m)
        UsdGeom.Imageable(sp.GetPrim()).MakeInvisible()
        c.card_centre = np.asarray(c.ro.work_centre, float) + [0, 0, self.CARD_UP]

    def exposure_probe(self, clones):
        """Render frame 0 of every clone with its reference card visible; return {idx: median over cameras that see the card of the 95th percentile linear luminance on the card's disc}."""
        import omni.replicator.core as rep
        from pxr import UsdGeom
        for c in clones:
            UsdGeom.Imageable(self.stage.GetPrimAtPath(f'{c.root}/ExposureCard')).MakeVisible(); self.sync(c, 0)
        rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
        rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
        out = {}
        for c in clones:
            vals = []
            for k, cam in enumerate(c.cams):
                uv, z = CM.project_cv(c.card_centre[None], cam['eye'], cam['R_wc'], cam['f_px'])
                u, v, z = float(uv[0, 0]), float(uv[0, 1]), float(z[0])
                rpx = cam['f_px'] * self.CARD_R / z if z > 0 else 0.
                if z <= 0.1 or rpx < 3.:
                    continue
                p95 = card_p95(np.asarray(c.ann[k]['rgb'].get_data()), u, v, rpx)
                if p95 is not None:
                    vals.append(p95)
            out[c.idx] = float(np.median(vals)) if vals else float('inf')
            UsdGeom.Imageable(self.stage.GetPrimAtPath(f'{c.root}/ExposureCard')).MakeInvisible()
        return out

    def set_key_light(self, c, light):
        from pxr import UsdLux, Gf, UsdGeom
        centre = np.asarray(c.ro.work_centre, float)
        az, el = np.radians(light['key_azimuth_deg']), np.radians(light['key_elevation_deg'])
        pos = centre + KEY_L * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        li = UsdLux.SphereLight(self.stage.GetPrimAtPath(c.root + '/Key'))
        li.GetIntensityAttr().Set(KEY_BASE * (KEY_L / 2.) ** 2 * light['key_intensity_scale']); li.GetColorAttr().Set(tuple(light['key_rgb']))
        xf = UsdGeom.Xformable(li.GetPrim()); ops = xf.GetOrderedXformOps(); ops[0].Set(Gf.Vec3d(*pos))
        c.light_pos = pos

    def enforce_exposure(self, clones, log=print):
        """Rejection rule: while a clone's exposure p95 is below EXPOSURE_MIN_P95, redraw its key light from the configured distribution (separate RNG stream) and re-measure.
        Records attempts / realised values in c.rdraw['light'] (the light dict stored with the episode). Returns {idx: record}."""
        from . import randomize as RZ
        rec = {c.idx: dict(measured=[], redraws=0, passed=False) for c in clones}
        for attempt in range(C.EXPOSURE_MAX_TRIES + 1):
            m = self.exposure_probe(clones)
            todo = []
            for c in clones:
                rec[c.idx]['measured'].append(m[c.idx])
                if not exposure_needs_redraw(m[c.idx]):
                    rec[c.idx]['passed'] = True
                else:
                    todo.append(c)
            log(f'  exposure attempt {attempt}: ' + ', '.join(f'{c.task}={m[c.idx]:.3f}' for c in clones))
            todo = [c for c in todo if not rec[c.idx]['passed']]
            if not todo or attempt == C.EXPOSURE_MAX_TRIES:
                break
            for c in todo:
                if 'light_original' not in c.rdraw:
                    c.rdraw['light_original'] = dict(c.rdraw['light'])
                rng = np.random.default_rng([RZ.RAND_SALT, 9100, int(c.rdraw['seed']), int(c.rdraw['draw_id']), attempt + 1])
                az, el = rng.uniform(*C.KEY_AZ), rng.uniform(*C.KEY_EL)
                cct = float(rng.uniform(*C.KEY_CCT))
                c.rdraw['light'].update(key_azimuth_deg=float(az), key_elevation_deg=float(el), key_intensity_scale=RZ._logu(rng, C.KEY_INTENSITY_SCALE), key_cct_K=cct, key_rgb=RZ.cct_to_rgb(cct))
                self.set_key_light(c, c.rdraw['light']); rec[c.idx]['redraws'] += 1
        for c in clones:
            rec[c.idx]['final_p95'] = rec[c.idx]['measured'][-1]
            c.rdraw['light']['exposure'] = rec[c.idx]
        return rec

    def _ground_and_texture(self, c, ap, surface):
        """Replace the infinite Newton ground plane by a finite quad (so clones never overlap) and apply the per-episode texture."""
        import newton
        from pxr import UsdGeom, Vt, Sdf
        model = c.ro.te.robot.model
        kinds = model.shape_type.numpy(); bodies = model.shape_body.numpy()
        info = {'texture': ap['texture'], 'ground_shapes': 0, 'textured_prims': 0}
        png = None
        if ap['texture'] != 'none':
            png = os.path.join(self.tex_dir, f"{c.task}_{c.rdraw['seed']}_{c.rdraw['draw_id']}.png")
            texture_png(png, ap['texture'], c.surface['color'], ap['texture_strength'], c.rdraw['noise_seed'])
        for shape, path in c.view.scene.shape_paths.items():
            prim = self.stage.GetPrimAtPath(path)
            if int(bodies[shape]) < 0 and int(kinds[shape]) == int(newton.GeoType.PLANE):
                mesh = UsdGeom.Mesh(prim)
                z = float(np.asarray(mesh.GetPointsAttr().Get(), float)[:, 2].mean())
                h = GROUND_HALF
                mesh.GetPointsAttr().Set(Vt.Vec3fArray([(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]))
                mesh.GetFaceVertexCountsAttr().Set([4]); mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
                prim.RemoveProperty('normals'); prim.RemoveProperty('primvars:normals')
                pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                s = 2 * h / (6. * ap['texture_scale'])
                pv.Set([(0, 0), (s, 0), (s, s), (0, s)])
                info['ground_shapes'] += 1
                if png:
                    bind_texture(self.stage, prim, f'{c.root}/TexMat_ground', png, c.surface['roughness']); info['textured_prims'] += 1
                continue
            if png and 'PresentationMaterials/table_' in str(self._bound_material(prim)):
                pv = UsdGeom.PrimvarsAPI(UsdGeom.Mesh(prim)).GetPrimvar('st')
                if pv and pv.IsDefined():
                    bind_texture(self.stage, prim, f'{c.root}/TexMat_{shape}', png, c.surface['roughness']); info['textured_prims'] += 1
        return info

    def _bound_material(self, prim):
        from pxr import UsdShade
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        return mat.GetPath() if mat else ''

    def _grape_tint(self, c, shift):
        """Hue-shift the grape skin material (render only)."""
        from pxr import UsdShade, Gf
        import colorsys
        for part in (c.view.grape.skin,):
            path = part.path + '_Material/Surface'
            sh = UsdShade.Shader.Get(self.stage, path)
            if sh:
                inp = sh.GetInput('diffuseColor'); col = inp.Get()
                h, s, v = colorsys.rgb_to_hsv(*col); inp.Set(tuple(colorsys.hsv_to_rgb((h + shift) % 1., s, v)))

    # ---------------------------------------------------------------- rendering
    def sync(self, c, t):
        ro = c.ro
        c.view.scene.sync(FakeState(ro.snap.body_q[t]))
        if c.task == 'grape':
            g, f = ro.snap.soft[t]
            c.view.grape.update(g); c.view.flap.update(f)
        for a, op in enumerate(c.markers):
            from pxr import Gf
            from scipy.spatial.transform import Rotation as _R
            tp = ro.snap.tool[t][a]
            op.Set(Gf.Vec3d(*[float(x) for x in (tp[:3] / 1000. * 5.0 + _R.from_quat(tp[3:7]).apply([0., 0., MARKER_FWD]))]))

    def render(self, clones, rt_subframes=4, progress=None, frames=None):
        """Render frames 0..T-1 of every clone (clones of different T finish at their own length). Returns {clone.idx: dict(rgb, depth, seg)}."""
        import omni.replicator.core as rep
        out = {}
        for c in clones:
            T = len(c.ro.snap); K = len(c.cams)
            out[c.idx] = {'rgb': np.zeros((K, T, C.IMG, C.IMG, 3), np.uint8)}
            if 'depth' in c.ann[0]: out[c.idx]['depth'] = np.zeros((K, T, C.IMG, C.IMG), np.float16)
            if 'seg' in c.ann[0]: out[c.idx]['seg'] = np.zeros((K, T, C.IMG, C.IMG), np.int32)
            c.enabled = True
        Tmax = max(len(c.ro.snap) for c in clones)
        for t in range(Tmax):
            act = [c for c in clones if t < len(c.ro.snap)]
            for c in clones:
                on = t < len(c.ro.snap)
                if on != getattr(c, 'enabled_now', None):
                    for p in c.products:
                        try: p.hydra_texture.set_updates_enabled(on)
                        except Exception: pass
                    c.enabled_now = on
            for c in act: self.sync(c, t)
            rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0., pause_timeline=False)   # flush the USD change (as IsaacEcmCamera.capture does)
            rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0., pause_timeline=False)
            for c in act:
                for k, an in enumerate(c.ann):
                    rgb = np.asarray(an['rgb'].get_data())
                    out[c.idx]['rgb'][k, t] = rgb[..., :3]
                    if 'depth' in an:
                        d = np.asarray(an['depth'].get_data()); d = np.where(np.isfinite(d), d, 0)
                        out[c.idx]['depth'][k, t] = d
                    if 'seg' in an:
                        seg = an['seg'].get_data(); ids = np.asarray(seg['data'])
                        out[c.idx]['seg'][k, t] = ids
                        c.seg_labels = seg['info']['idToLabels']
            if progress and t % 50 == 0: progress(t, Tmax)
        return out

    def remove(self, c):
        for an, prod in zip(c.ann, c.products):
            for a in an.values():
                try: a.detach(prod)
                except Exception: pass
            try: prod.destroy()
            except Exception: pass
        try: c.view.close()
        except Exception: pass
        self.stage.RemovePrim(c.root)
        self.clones.remove(c)


def seg_to_source_ids(c, seg):
    """Map an instance-id segmentation result to the task view's source ids (tools 1, static 0 / table 2, objects per view) via registered prim paths."""
    ids = np.asarray(seg['data']); labels = seg['info']['idToLabels']
    out = np.full(ids.shape, -1, np.int16)
    reg = c.view.camera.objects
    for iid, path in labels.items():
        path = path if isinstance(path, str) else str(path)
        m = [r for r in reg if path == r or path.startswith(r + '/')]
        if m:
            out[ids == int(iid)] = reg[max(m, key=len)]
    return out


def usd_camera_drift(c):
    """Max abs difference between each camera prim's current USD transform and the stored pose (cameras must be fixed): 0 expected."""
    from pxr import UsdGeom
    worst = 0.
    for k, cam in enumerate(c.cams):
        prim = c.view.stage.GetPrimAtPath(c.cam_paths[k])
        m = np.array(UsdGeom.Xformable(prim).GetLocalTransformation()).T
        R = cam['R_wc']; usd = np.eye(4); usd[:3, 0] = R[:, 0]; usd[:3, 1] = -R[:, 1]; usd[:3, 2] = -R[:, 2]; usd[:3, 3] = cam['eye']
        worst = max(worst, float(np.abs(m - usd).max()))
    return worst

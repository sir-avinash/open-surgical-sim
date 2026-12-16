"""Render-only meshes and materials for GrapePeel (additive; presentation.py is untouched).

* GrapeSkin: Loop-subdivided smooth skin of the soft grape (levels=3) split in two meshes that share points and normals: the red glossy shell (everything
  outside the strip footprint) and the exposed flesh (inside it) with a wet specular material and per-vertex colour (darker, deeper amber near the cut
  edges, lighter toward the middle). The cut-out follows the strip's irregular outline with a wobbling margin, 1.5 mm inside the strip edge, so no flesh
  shows while the skin is intact. The skin mesh is built from the grape particles, so it dents where the jaw presses in.
* FlapSlab: the strip drawn on a 3x finer grid (bilinear from the cloth particles) as a thin two-sided skin slab (thickness = env.SKIN_T): outer face red
  glossy, inner face pale, plus a pale rim wall along the perimeter so the torn edge has visible thickness. Torn edges: the seam opens behind the tip
  (env.seam_opening: zero at the tip, a few mm to open, slowly widening), the boundary lifts and curls, gets a fine jagged noise (a few tenths of a mm,
  only where torn) and is pushed aside near the jaw so the skin parts around it. Render only; physics uses the cloth particles.
* GrapeView: SceneView that feeds each mesh its own particles and gives the skewer a wood material.
"""
import numpy as np
import scipy.sparse as sp
from .presentation import SceneView, SoftMesh, _bind_pbr
from .smooth_skin import loop_subdivide, vertex_normals

SKIN = dict(color=(.62, .06, .07), metallic=0., roughness=.35)       # red, glossy
FLESH_ROUGH = .14                                                     # wet
FLAP_INNER = dict(color=(.80, .60, .32), metallic=0., roughness=.4)   # inner side of the peeled skin
RIM = dict(color=(.93, .66, .52), metallic=0., roughness=.35)         # translucent-looking pale skin edge
WOOD = dict(color=(.55, .37, .17), metallic=0., roughness=.7)
GLOSS = .08                                                           # specular strength of the skin (SoftMesh binds matte)
DEEP = np.array([.34, .17, .04]); MID = np.array([.66, .42, .10]); LIGHT = np.array([.84, .60, .17])   # flesh colours: edge shadow, body, centre


def _gloss(stage, mesh, spec, specular=GLOSS):
    _bind_pbr(stage, mesh.mesh.GetPrim(), mesh.path + '_Material', spec['color'], spec['metallic'], spec['roughness'], specular=specular)


def _bind_vcolor(stage, prim, path, roughness, specular):
    """Material whose diffuse colour is the mesh's per-vertex displayColor primvar (used for the flesh only)."""
    from pxr import UsdShade, Sdf
    material = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + '/Surface'); surf.CreateIdAttr('UsdPreviewSurface')
    rd = UsdShade.Shader.Define(stage, path + '/Color'); rd.CreateIdAttr('UsdPrimvarReader_float3')
    rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor'); rd.CreateOutput('result', Sdf.ValueTypeNames.Float3)
    surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), 'result')
    surf.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    surf.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    surf.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set((specular,) * 3)
    surf.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)


class _Part(SoftMesh):
    """SoftMesh over a face subset (faces index the caller's vertex array); points/normals are set by the caller."""

    def __init__(self, stage, path, faces, spec, source_id):
        super().__init__(stage, path, faces, spec, source_id=source_id)
        from pxr import UsdGeom
        self.mesh.CreateNormalsAttr(); self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    def set(self, pts, normals):
        from pxr import Vt
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32)))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))


def _strip_frame(env):
    """Per-row centre line, lateral unit vectors and signed left/right edge offsets of the (irregular) strip at rest."""
    rows, cols = env.flap_rows, env.flap_cols
    P = env.flap_rest.reshape(rows, cols, 3)
    cl = P.mean(1)
    lat = P[:, -1] - P[:, 0]; lat /= np.linalg.norm(lat, axis=1, keepdims=True)
    wl = np.einsum('ij,ij->i', P[:, 0] - cl, lat); wr = np.einsum('ij,ij->i', P[:, -1] - cl, lat)
    return cl, lat, wl, wr


class GrapeSkin:
    MARGIN = 0.0010      # the flesh cut-out is this far inside the strip edge (hidden under the skin slab until the seam opens)

    def __init__(self, stage, root, env, levels=3):
        self.env = env
        self.faces, self.M = loop_subdivide(env.grape_faces, env.n_grape, levels)
        rest = np.asarray(self.M @ env.grape_rest.astype(np.float64))
        cen = rest[self.faces].mean(1)
        in_strip, _ = self._strip_mask(env, cen)
        self.n_flesh, self.n_skin = int(in_strip.sum()), int((~in_strip).sum())
        self.skin = _Part(stage, root + '_Skin', self.faces[~in_strip], SKIN, 3)
        self.flesh = _Part(stage, root + '_Flesh', self.faces[in_strip], SKIN, 4)
        _gloss(stage, self.skin, SKIN)
        # flesh: per-vertex colour (shadowed near the cut edge) and a wet material
        _, edge = self._strip_mask(env, rest)
        t = np.clip(edge / 0.007, 0, 1); t = t * t * (3 - 2 * t)
        c = DEEP[None] * (1 - t[:, None]) + MID[None] * t[:, None]
        u = np.clip((edge - 0.007) / 0.012, 0, 1)
        c = c * (1 - u[:, None]) + LIGHT[None] * u[:, None]
        from pxr import UsdGeom, Vt, Gf
        self.flesh.mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, x)) for x in c]))
        UsdGeom.Gprim(self.flesh.mesh.GetPrim()).GetDisplayColorPrimvar().SetInterpolation(UsdGeom.Tokens.vertex)
        _bind_vcolor(stage, self.flesh.mesh.GetPrim(), self.flesh.path + '_VMaterial', FLESH_ROUGH, .30)
        self.meshes = [self.skin, self.flesh]

    @classmethod
    def _strip_mask(cls, env, pts):
        """(inside, edge_distance): inside = point lies within the strip outline shrunk by a wobbling margin; edge_distance = distance (scene) to that outline."""
        rows = env.flap_rows
        cl, lat, wl, wr = _strip_frame(env)
        d = np.linalg.norm(pts[:, None] - cl[None], axis=2)
        i = d.argmin(1)
        lo = np.clip(i, 1, rows - 1) - 1                          # segment [lo, lo+1] around the nearest centre-line point
        hi = lo + 1
        ab = cl[hi] - cl[lo]
        fc = np.clip(np.einsum('ij,ij->i', pts - cl[lo], ab) / np.einsum('ij,ij->i', ab, ab), 0, 1)
        c0 = cl[lo] + ab * fc[:, None]
        l0 = lat[lo] + (lat[hi] - lat[lo]) * fc[:, None]; l0 /= np.linalg.norm(l0, axis=1, keepdims=True)
        wl_i = wl[lo] + (wl[hi] - wl[lo]) * fc; wr_i = wr[lo] + (wr[hi] - wr[lo]) * fc
        w = np.einsum('ij,ij->i', pts - c0, l0)
        t = (lo + fc) / (rows - 1)
        rs = np.random.RandomState(int(abs(env.seam_gap.sum()) * 1e6) % (2 ** 31))
        ph = rs.uniform(0, 2 * np.pi, 4)
        wob = 0.0003 * (np.sin(2 * np.pi * t * 5 + ph[0]) + np.sin(2 * np.pi * t * 11 + ph[1])) / 2
        wob2 = 0.0003 * (np.sin(2 * np.pi * t * 6 + ph[2]) + np.sin(2 * np.pi * t * 13 + ph[3])) / 2
        left = wl_i + cls.MARGIN + wob; right = wr_i - cls.MARGIN + wob2
        along0 = (pts - cl[0]) @ ((cl[1] - cl[0]) / np.linalg.norm(cl[1] - cl[0]))
        along1 = (pts - cl[-1]) @ ((cl[-1] - cl[-2]) / np.linalg.norm(cl[-1] - cl[-2]))
        edge = np.minimum(np.minimum(w - left, right - w), np.minimum(along0 - 0.006, -along1 - 0.006))
        near = d.min(1) < 0.012
        return (edge > 0) & near, np.where(near, np.maximum(edge, 0.), 0.)

    def update(self, points):
        pts = np.asarray(self.M @ np.asarray(points, np.float64))
        # the jaw sits in the grape: skin vertices inside a jaw pad box are pushed out to its surface (same projection as the physics, 0.4 mm contact), so the skin
        # wraps the pad and the flesh is pushed aside around it
        from vantage.tasks.grape_peel import project_out_of_boxes
        project_out_of_boxes(pts, self.env.jaw_boxes_world(), 0.0004)
        n = vertex_normals(pts, self.faces)
        self.skin.set(pts, n); self.flesh.set(pts, n)


class FlapSlab:
    K = 3             # render grid refinement over the cloth grid
    OUT = -0.00048    # slab centre offset along the flap normal (top face ends 0.1 mm under the ellipsoid: flush with the smooth skin)
    JIT_IN = 0.00035  # boundary jag (in plane), scene
    JIT_N = 0.0002    # boundary jag (normal)
    JAW_R = 0.009     # skin edges part around the jaw within this horizontal radius of the tip
    JAW_PART = 0.0035
    OVERHANG = 0.0012  # intact skin: the slab edge overhangs the strip outline by this much so no flesh/rim can leak at rest; it recedes as the seam opens

    def __init__(self, stage, root, env):
        self.env = env
        rows, cols, K = env.flap_rows, env.flap_cols, self.K
        RF, CF = (rows - 1) * K + 1, (cols - 1) * K + 1
        self.RF, self.CF = RF, CF
        r, c, v = [], [], []
        for a in range(RF):
            i = min(a // K, rows - 2); fa = (a - i * K) / K
            for b in range(CF):
                j = min(b // K, cols - 2); fb = (b - j * K) / K
                for (ii, jj, ww) in ((i, j, (1 - fa) * (1 - fb)), (i + 1, j, fa * (1 - fb)), (i, j + 1, (1 - fa) * fb), (i + 1, j + 1, fa * fb)):
                    r.append(a * CF + b); c.append(ii * cols + jj); v.append(ww)
        self.Mf = sp.csr_matrix((v, (r, c)), shape=(RF * CF, env.n_flap))
        tris = []
        for a in range(RF - 1):
            for b in range(CF - 1):
                v00, v10, v01, v11 = a * CF + b, (a + 1) * CF + b, a * CF + b + 1, (a + 1) * CF + b + 1
                tris += [(v00, v10, v01), (v01, v10, v11)]
        tris = np.array(tris)
        p0 = np.asarray(self.Mf @ env.flap_rest)
        nrm = np.cross(p0[tris[:, 1]] - p0[tris[:, 0]], p0[tris[:, 2]] - p0[tris[:, 0]])
        if (np.einsum('ij,ij->i', nrm, p0[tris].mean(1) - env.gC) < 0).mean() > .5:
            tris = tris[:, [0, 2, 1]]
        self.tris = tris
        # perimeter in path order (left edge down, far end across, right edge up); the tab end (row 0) is not part of the seam
        per = [a * CF for a in range(RF)] + [(RF - 1) * CF + b for b in range(1, CF)] + [a * CF + CF - 1 for a in range(RF - 2, -1, -1)]
        self.per = np.array(per)
        rs = np.random.RandomState(int(abs(env.seam_gap.sum()) * 3e6) % (2 ** 31))
        k = np.ones(5) / 5.
        self.jit_in = np.convolve(rs.randn(len(per) + 8), k, mode='same')[4:-4] * 2.2
        self.jit_n = np.convolve(rs.randn(len(per) + 8), k, mode='same')[4:-4] * 2.2
        self.seam_s_f = np.asarray(self.Mf @ env.seam_path_s)[self.per]       # arc coordinate of each perimeter vertex (interpolated along its edge)
        self.thick0 = env.SKIN_T
        self.top = _Part(stage, root + '_Top', tris, SKIN, 5)
        self.bot = _Part(stage, root + '_Under', tris[:, [0, 2, 1]], FLAP_INNER, 5)
        n = len(per)
        wall = []
        for q in range(n - 1):
            a0, a1, b0, b1 = q, q + 1, n + q, n + q + 1
            wall += [(a0, a1, b1), (a0, b1, b0)]
        self.wall_faces = np.array(wall)
        self.rim = _Part(stage, root + '_Rim', self.wall_faces, RIM, 5)
        _gloss(stage, self.top, SKIN)
        self.meshes = [self.top, self.bot, self.rim]

    def update(self, points):
        env = self.env
        p = np.asarray(self.Mf @ np.asarray(points, np.float64))
        n = vertex_normals(p, self.tris)
        gap, curl = env.seam_opening()
        per = self.per
        op = np.zeros(len(p))
        cl0 = env.flap_rest.reshape(env.flap_rows, env.flap_cols, 3).mean(1)
        tdir0 = cl0[0] - cl0[1]; tdir0 /= np.linalg.norm(tdir0)
        p[:self.CF] += tdir0 * self.OVERHANG                                  # tab end overhangs too (the free end stays covered while intact)
        p[per] -= np.asarray(self.Mf @ env.seam_inward)[per] / (np.linalg.norm(np.asarray(self.Mf @ env.seam_inward)[per], axis=1, keepdims=True) + 1e-12) * self.OVERHANG
        if gap.any() or curl.any():
            disp = np.asarray(self.Mf @ (env.seam_inward * gap[:, None]))
            cf = np.asarray(self.Mf @ curl)
            gf = np.asarray(self.Mf @ gap)
            op = np.clip(gf / (0.5 * env.GAP_BASE), 0, 1)
            p = p + disp + n * cf[:, None]
            u_in = np.asarray(self.Mf @ env.seam_inward)[per]; u_in /= (np.linalg.norm(u_in, axis=1, keepdims=True) + 1e-12)
            p[per] += u_in * (self.OVERHANG * op[per])[:, None]
            inw = disp[per] / (np.linalg.norm(disp[per], axis=1, keepdims=True) + 1e-12)       # fine ragged rim, only where torn
            p[per] += inw * (self.jit_in * self.JIT_IN * op[per])[:, None] + n[per] * (self.jit_n * self.JIT_N * op[per])[:, None]
        # skin edges part around the jaw: boundary vertices behind/at the tip and near it are pushed away from the jaw axis
        tip = env.tip_xyz[0]
        if env.tear_progress > 0 and env.seam_on.any():
            dxy = p[per, :2] - tip[:2]
            dist = np.linalg.norm(dxy, axis=1)
            sel = (dist < self.JAW_R) & (self.seam_s_f <= env.tear_progress + 0.002)
            if sel.any():
                m = self.JAW_PART * (1 - dist[sel] / self.JAW_R) ** 2
                dirv = np.c_[dxy[sel] / (dist[sel][:, None] + 1e-9), np.zeros(sel.sum())]
                p[per[sel]] += dirv * m[:, None]
        n = vertex_normals(p, self.tris)
        half = 0.5 * self.thick0
        th = 1. + 0.8 * op
        top = p + n * (self.OUT + half * th)[:, None]
        bot = p + n * (self.OUT - half * th)[:, None]
        self.top.set(top, n); self.bot.set(bot, -n)
        wth = (op[per] * (1. + 0.8 * op[per]))[:, None]                      # the rim wall has zero height while the skin is intact
        wall_pts = np.vstack([p[per] + n[per] * (self.OUT + half * wth), p[per] + n[per] * (self.OUT - half * wth)])
        self.rim.set(wall_pts, vertex_normals(wall_pts, self.wall_faces))


class GrapeView(SceneView):
    def __init__(self, env, stage, *, root, grape, flap, **kw):
        self.grape, self.flap = grape, flap
        soft = grape.meshes + flap.meshes
        super().__init__(env, stage, root=root, soft=soft, **kw)
        self._wood()

    def _skewer_shape(self):
        m = self.env.robot.model
        import newton
        return [i for i in self.scene.shape_paths if int(m.shape_body.numpy()[i]) < 0 and int(m.shape_type.numpy()[i]) == int(newton.GeoType.CAPSULE)]

    def _wood(self):
        for i in self._skewer_shape():
            _bind_pbr(self.stage, self.stage.GetPrimAtPath(self.scene.shape_paths[i]), f'{self.root}/PresentationMaterials/skewer_{i}',
                      WOOD['color'], WOOD['metallic'], WOOD['roughness'], specular=0.)

    def post_materials(self, surface):
        super().post_materials(surface)
        self._wood()

    def sync(self):
        self.scene.sync(self.env.robot.state)
        self.grape.update(self.env.grape_pos())
        self.flap.update(self.env.flap_pos())
        self._sync_camera()

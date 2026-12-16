"""Scene-geometry clearance for the dataset cameras.

Checking a camera only against sampled points of the PSM kinematic chains lets eyes sit against non-PSM geometry (a black slab, a translucent blob, the large remote-centre (RCM)
spheres). `SceneGeom` holds every visible non-plane Newton shape of a task at a set of sampled frames (spheres exactly, boxes as oriented boxes, everything else by its collision radius)
and measures (a) the distance from the camera eye to any shape, (b) the distance from the eye->work-point segment (eye side) to any shape that is not a robot arm link (RCM spheres count).
"""
import numpy as np
from scipy.spatial.transform import Rotation

EYE_MARGIN = 0.15        # sim units (30 mm real): eye to the surface of any shape on any sampled frame
SEG_MARGIN = 0.03        # sim units (6 mm real): eye->work-point segment to any non-arm shape
SEG_FRAC = (0.05, 0.70)  # part of the segment tested (the work-point end is left out: objects stand there)
SEG_SAMPLES = 24


class SceneGeom:
    """Spheres exact, boxes as oriented boxes (visible or not: collision boxes are real walls / slabs), meshes by up to MESH_SAMPLES of their (scaled) vertices with a MESH_SLACK radius
    (a bounding sphere about the mesh origin is far too large for the arm links and the table: measured radii 1.2-2.3 sim units). Ground planes / meshes beyond 1e3 are skipped."""
    MESH_SAMPLES = 160
    MESH_SLACK = 0.02

    def __init__(self, model, body_q_frames, every=6):
        import newton
        st = model.shape_type.numpy(); sb = model.shape_body.numpy(); sc = model.shape_scale.numpy(); fl = model.shape_flags.numpy()
        rad = model.shape_collision_radius.numpy(); xf = model.shape_transform.numpy(); src = model.shape_source
        lab = list(model.body_label)
        vis = int(newton.ShapeFlags.VISIBLE)
        T_ = {k: int(getattr(newton.GeoType, k)) for k in ('PLANE', 'SPHERE', 'BOX', 'MESH', 'CONVEX_MESH')}
        shapes = []                              # (body, local_p, local_R, kind, payload, name)
        for i in range(len(st)):
            t = int(st[i])
            if t == T_['PLANE'] or not np.isfinite(rad[i]) or rad[i] > 1e3:
                continue
            b = int(sb[i]); name = lab[b].split('/')[-1] if b >= 0 else 'WORLD'
            lp = xf[i][:3].astype(float); lR = Rotation.from_quat(xf[i][3:7].astype(float)).as_matrix()
            if t == T_['SPHERE']:
                shapes.append((b, lp, lR, 'sphere', float(sc[i][0]), name))
            elif t == T_['BOX']:
                shapes.append((b, lp, lR, 'box', sc[i][:3].astype(float), name))
            elif t in (T_['MESH'], T_['CONVEX_MESH']) and (int(fl[i]) & vis) and src[i] is not None:
                v = np.asarray(src[i].vertices, float) * sc[i][None, :3].astype(float)
                if len(v) > self.MESH_SAMPLES:
                    v = v[np.random.default_rng(i).choice(len(v), self.MESH_SAMPLES, replace=False)]
                shapes.append((b, lp, lR, 'mesh', v, name))
        self.names = [s_[5] for s_ in shapes]
        self.kind = [s_[3] for s_ in shapes]
        self.n = len(shapes)
        arm = np.array([n.startswith(('psm', 'ecm')) and 'remote_center' not in n for n in self.names])
        self.seg_shapes = ~arm                  # arm links are exempt from the view-segment test; RCM spheres and everything else are tested
        self.frames = list(range(0, len(body_q_frames), every))
        # world points per sampled frame: spheres (centre,radius), boxes (centre,R,half), meshes (points)
        self.sph = []; self.box = []; self.pts = []     # lists of (name_idx, [per frame arrays])
        for j, (b, lp, lR, kind, pay, name) in enumerate(shapes):
            per = []
            for t in self.frames:
                if b >= 0:
                    q = body_q_frames[t][b].astype(float); Rb = Rotation.from_quat(q[3:7]).as_matrix(); P = q[:3] + Rb @ lp; Rm = Rb @ lR
                else:
                    P, Rm = lp, lR
                per.append((P, Rm))
            if kind == 'sphere':
                self.sph.append((j, np.stack([p for p, _ in per]), pay))
            elif kind == 'box':
                self.box.append((j, np.stack([p for p, _ in per]), np.stack([r for _, r in per]), pay))
            else:
                self.pts.append((j, np.stack([(pay @ r.T) + p for p, r in per])))         # (F, V, 3)

    def _min_dists(self, X, only=None):
        """X (F,M,3) query points per sampled frame -> (min signed-ish distance, shape name) over shapes in `only` (bool mask over shapes) or all."""
        best, who = np.inf, None
        for j, C_, r in self.sph:
            if only is not None and not only[j]: continue
            d = np.linalg.norm(X[:, :, None, :] - C_[:, None, None, :], axis=-1).min() - r
            if d < best: best, who = float(d), self.names[j]
        for j, C_, R_, h in self.box:
            if only is not None and not only[j]: continue
            loc = np.einsum('fmj,fjk->fmk', X - C_[:, None, :], R_)
            q = np.abs(loc) - h[None, None, :]
            d = float((np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)).min())
            if d < best: best, who = d, self.names[j]
        for j, P_ in self.pts:
            if only is not None and not only[j]: continue
            d = float(np.linalg.norm(X[:, :, None, :] - P_[:, None, :, :], axis=-1).min()) - self.MESH_SLACK
            if d < best: best, who = d, self.names[j]
        return best, who

    def eye_clearance(self, eye):
        X = np.broadcast_to(np.asarray(eye, float), (len(self.frames), 1, 3))
        return self._min_dists(X)

    def segment_clearance(self, eye, targets):
        tg = np.asarray(targets, float)[self.frames]
        fr = np.linspace(SEG_FRAC[0], SEG_FRAC[1], SEG_SAMPLES)
        X = np.asarray(eye, float)[None, None, :] * (1 - fr)[None, :, None] + tg[:, None, :] * fr[None, :, None]
        return self._min_dists(X, only=self.seg_shapes)

    def blocks(self, eye, targets):
        """-> reason string or None."""
        c, n = self.eye_clearance(eye)
        if c < EYE_MARGIN:
            return f'eye {c:.3f} from {n}'
        c, n = self.segment_clearance(eye, targets)
        if c < SEG_MARGIN:
            return f'view segment {c:.3f} through {n}'
        return None

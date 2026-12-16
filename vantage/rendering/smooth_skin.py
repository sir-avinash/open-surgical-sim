"""Render-only smooth skin for a tetrahedral soft body (additive helper; physics and particles are untouched).

The boundary triangles of the tet mesh are Loop-subdivided (fixed topology, so the whole skin is one sparse matrix applied
to the particle positions each frame) and drawn with vertex-averaged normals, so individual tetrahedra are not visible.
"""
import numpy as np
import scipy.sparse as sp
from .presentation import SoftMesh


def _loop_level(faces, nv):
    """One Loop subdivision of a closed triangle mesh. Returns (faces', M) with new_points = M @ points (M: nv' x nv)."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    opp = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    uniq, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(-1)
    ne = len(uniq); rows, cols, vals = [], [], []
    opp_a = np.full(ne, -1); opp_b = np.full(ne, -1)
    for k in range(len(inv)):
        (opp_a if opp_a[inv[k]] < 0 else opp_b)[inv[k]] = opp[k]
    for i, (a, b) in enumerate(uniq):
        r = nv + i
        if opp_b[i] >= 0:
            rows += [r] * 4; cols += [a, b, opp_a[i], opp_b[i]]; vals += [.375, .375, .125, .125]
        else:
            rows += [r] * 2; cols += [a, b]; vals += [.5, .5]
    nbr = [set() for _ in range(nv)]
    for a, b in uniq: nbr[a].add(b); nbr[b].add(a)
    for v in range(nv):
        n = len(nbr[v])
        if n == 0:
            rows.append(v); cols.append(v); vals.append(1.); continue
        beta = 3. / 16 if n == 3 else 3. / (8 * n)
        rows.append(v); cols.append(v); vals.append(1 - n * beta)
        for u in nbr[v]: rows.append(v); cols.append(u); vals.append(beta)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(nv + ne, nv))
    lookup = {(a, b): nv + i for i, (a, b) in enumerate(uniq)}
    mid = lambda a, b: lookup[(min(a, b), max(a, b))]
    out = []
    for a, b, c in faces:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(out), M


def loop_subdivide(faces, nv, levels=2):
    faces = np.asarray(faces).reshape(-1, 3); M = sp.identity(nv, format='csr')
    for _ in range(levels):
        faces, Mi = _loop_level(faces, M.shape[0]); M = Mi @ M
    return faces, M


def vertex_normals(points, faces):
    p = np.asarray(points, np.float64)
    fn = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])   # area weighted
    vn = np.zeros_like(p)
    for k in range(3): np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def neighbour_normal_angles(points, faces):
    """Angles (deg) between face normals of triangles sharing an edge, and between the shading normals the renderer
    interpolates across that edge: (face_normal_angles, vertex_normal_angles_at_edge_endpoints)."""
    p = np.asarray(points, np.float64); faces = np.asarray(faces)
    fn = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vn = vertex_normals(p, faces)
    edges = {}
    for f, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)): edges.setdefault((min(u, v), max(u, v)), []).append(f)
    fa = [np.degrees(np.arccos(np.clip(fn[f[0]] @ fn[f[1]], -1, 1))) for f in edges.values() if len(f) == 2]
    va = [np.degrees(np.arccos(np.clip(vn[u] @ vn[v], -1, 1))) for (u, v) in edges]
    return np.array(fa), np.array(va)


class SmoothSkin(SoftMesh):
    """SoftMesh drawn from a Loop-subdivided boundary skin with smooth vertex normals."""

    def __init__(self, stage, path, boundary_faces, role_spec, nparticles, *, levels=2, source_id=3):
        faces, self.M = loop_subdivide(boundary_faces, nparticles, levels)
        self.skin_faces = faces
        super().__init__(stage, path, faces, role_spec, source_id=source_id)
        from pxr import UsdGeom
        self.mesh.CreateNormalsAttr(); self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    def update(self, points):
        from pxr import Vt
        pts = np.asarray(self.M @ np.asarray(points, np.float64))
        self.last_points = pts
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32)))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertex_normals(pts, self.skin_faces), dtype=np.float32)))

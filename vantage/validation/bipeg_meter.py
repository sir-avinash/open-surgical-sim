"""Per-physics-tick penetration meter for BiPegTransfer (tool vs environment, tool vs block, arm vs arm).

Built on the same live MuJoCo state as contact_meter.ContactMeter (which it also drives, so the
tool-vs-support contact depth and geometric depth are reported unchanged), plus signed geometric
distances (mujoco.mj_geomDistance; negative = interpenetration, sim units, SI = sim / 5):

  tool geom (per arm, part roll/pitch/gripper1/gripper2)  vs
     peg_target | peg_other | board | table | ground | block_target | block_other | other-arm tool geom

For every phase label supplied by the caller the meter keeps, per (arm:part|category), the minimum
signed distance seen on any tick, the worst MuJoCo contact depth and the tick count. Penetration
is max(0, -distance). Nothing here reads oracle state; the phase label is only a bookkeeping key.
"""
import itertools
import mujoco
import numpy as np
from .contact_meter import ContactMeter, _verts

CUT = .05   # sim units: distance query cutoff


def _closest_on_simplex(S):
    """Closest point to the origin on the convex hull of the rows of S (<= 4 points), by subset enumeration."""
    best, bw = None, None
    for r in range(1, len(S) + 1):
        for idx in itertools.combinations(range(len(S)), r):
            P = S[list(idx)]
            if r == 1:
                w = np.ones(1)
            else:
                A = (P[1:] - P[0]).T
                G = A.T @ A
                try:
                    lam = np.linalg.solve(G + 1e-14 * np.eye(r - 1), -A.T @ P[0])
                except np.linalg.LinAlgError:
                    continue
                w = np.r_[1 - lam.sum(), lam]
                if np.any(w < -1e-12): continue
            q = w @ P
            if best is None or q @ q < best @ best - 1e-15: best, bw, bidx = q, w, idx
    return best, bidx, bw


def convex_distance(V1, V2, iters=40):
    """GJK distance between two convex vertex sets (0 when they overlap). Needed because mj_geomDistance
    returns 0 for many non-touching box-box pairs."""
    d = V1[0] - V2[0]
    S = np.array([d]); 
    for _ in range(iters):
        q, idx, w = _closest_on_simplex(S)
        S = S[list(idx)]
        if q @ q < 1e-18: return 0.
        dirn = -q
        p = V1[np.argmax(V1 @ dirn)] - V2[np.argmax(V2 @ -dirn)]
        if p @ dirn - q @ dirn < 1e-9 * max(1., np.linalg.norm(q)) and True:
            return float(np.linalg.norm(q))
        if len(S) == 4: return 0.
        S = np.vstack([S, p])
    return float(np.linalg.norm(_closest_on_simplex(S)[0]))


def geom_distance(m, d, g, o, ft):
    """Signed-ish distance: GJK on vertex sets when both geoms have vertices (box/mesh), else mj_geomDistance.
    mj_geomDistance was found to return exactly 0 for many non-touching box-box and mesh pairs."""
    v1 = _verts(m, d, g); v2 = _verts(m, d, o)
    if v1 is not None and v2 is not None:
        return convex_distance(v1, v2)
    return mujoco.mj_geomDistance(m, d, g, o, CUT, ft)


class BiPegMeter:
    def __init__(self, env):
        t = getattr(getattr(env, 'unwrapped', env), 'legacy', getattr(env, 'unwrapped', env))
        self.env = t
        self.m, self.d = t.robot.solver.mj_model, t.robot.solver.mj_data
        self.base = ContactMeter(t.robot, needle_body=f'block{t.target_block}_baseLink')
        self.cat, self.tool = {}, {}
        goal_peg = int(np.argmin(np.linalg.norm(t.peg_positions - t.goal, axis=1)))
        for g in range(self.m.ngeom):
            n = self.m.body(int(self.m.geom_bodyid[g])).name
            if '_tool_' in n:
                arm = 1 if n.startswith('psm2_') else 0
                self.tool[g] = (arm, n.split('_tool_')[1].replace('_link', ''))
            elif n == f'block{t.target_block}_baseLink': self.cat[g] = 'block_target'
            elif n.startswith('block'): self.cat[g] = 'block_other'
            elif n == f'peg_board_peg_{goal_peg + 1}': self.cat[g] = 'peg_target'
            elif n.startswith('peg_board_peg'): self.cat[g] = 'peg_other'
            elif n == 'peg_board_baseLink': self.cat[g] = 'board'
            elif n.startswith('table'): self.cat[g] = 'table'
            elif n == 'world': self.cat[g] = 'ground'
        for g, c in self.cat.items():
            if c == 'board' and g not in self.base.support_geoms: self.base.support_geoms.append(g)
        self.vclear = {}     # phase -> tool part -> min (lowest vertex - support top), from the base meter
        self.phase = 'setup'
        self.step = 0
        self.stats = {}      # phase -> key -> [min_dist, max_contact_depth, ticks_in_contact]
        self.ticks = []      # compact per-tick log
        self._ft = np.zeros(6)
        self.enabled = True
        orig = t.robot.step

        def wrapped(*a, **k):
            r = orig(*a, **k)
            if self.enabled: self.tick()
            return r
        t.robot.step = wrapped

    def tick(self):
        m, d = self.m, self.d
        ph = self.stats.setdefault(self.phase, {})
        row = self.base.tick(self.step)
        vc = self.vclear.setdefault(self.phase, {})
        for k, v in row['clearance'].items():
            if v < vc.get(k, 9.): vc[k] = v
        xp, rb = d.geom_xpos, m.geom_rbound
        for g, (arm, part) in self.tool.items():
            for o, c in self.cat.items():
                # broad phase: bounding spheres farther apart than the cutoff cannot be within CUT
                if np.linalg.norm(xp[g] - xp[o]) > rb[g] + (rb[o] if rb[o] > 0 else 1e3) + CUT: continue
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and m.geom_type[o] == mujoco.mjtGeom.mjGEOM_BOX:
                    continue   # box-box vs slabs: clearance comes from the vertex meter (vclear)
                dist = geom_distance(m, d, g, o, self._ft)
                e = ph.setdefault(f'arm{arm}:{part}|{c}', [9., 0., 0])
                if dist < e[0]: e[0] = float(dist)
            for o, (arm2, part2) in self.tool.items():
                if arm2 != arm and o > g:
                    if np.linalg.norm(xp[g] - xp[o]) > rb[g] + rb[o] + CUT: continue
                    dist = geom_distance(m, d, g, o, self._ft)
                    e = ph.setdefault(f'arm{arm}:{part}|arm{arm2}:{part2}', [9., 0., 0])
                    if dist < e[0]: e[0] = float(dist)
        for c in d.contact:
            a, b = int(c.geom[0]), int(c.geom[1])
            for x, y in ((a, b), (b, a)):
                if x in self.tool:
                    arm, part = self.tool[x]
                    if y in self.cat: key = f'arm{arm}:{part}|{self.cat[y]}'
                    elif y in self.tool and self.tool[y][0] != arm: key = f'arm{arm}:{part}|arm{self.tool[y][0]}:{self.tool[y][1]}'
                    else: continue
                    if x == b and y in self.tool: continue   # count arm-arm pairs once
                    e = ph.setdefault(key, [9., 0., 0])
                    e[1] = max(e[1], -float(c.dist))
                    if c.dist <= 0: e[2] += 1

    def worst(self, phases=None, exclude=()):
        """Worst penetration (max over ticks, sim units) per key; `exclude` drops keys containing any substring."""
        out = {}
        for ph, ks in self.stats.items():
            if phases is not None and ph not in phases: continue
            for k, (dist, depth, _) in ks.items():
                if any(x in k for x in exclude): continue
                out[k] = max(out.get(k, 0.), -dist if dist < 0 else 0., depth)
        return out

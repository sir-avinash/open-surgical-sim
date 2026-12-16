"""Per-physics-tick tool-vs-support-surface penetration meter (MuJoCo contact data + geometry).

Two independent measures, both from the live simulator state (never from the oracle):
  * contact depth: -dist of every MuJoCo contact between a tool geom (bodies named *tool_*)
    and a support geom (table, tray, pad, ground). MuJoCo only emits a contact when the
    shapes overlap (margin 0) so any entry here is a real penetration; None means no contact.
  * geometric depth: lowest world z of every tool collision shape minus the top of the
    support surface under that lowest point (pad / tray rim / table / ground), computed from
    box corners or convex-mesh vertices. Negative clearance = the shape is below the surface.
All depths are in simulator units (SCALING=5, so SI = sim / 5).
"""
import mujoco
import numpy as np

SUPPORT_KEYS = ('table_', 'tray_')


def _body_name(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ''


def _verts(m, d, g):
    """World-frame vertices of a box or convex mesh geom."""
    R = d.geom_xmat[g].reshape(3, 3)
    p = d.geom_xpos[g]
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        s = m.geom_size[g]
        c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s
        return p + c @ R.T
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = int(m.geom_dataid[g]); a = int(m.mesh_vertadr[k]); n = int(m.mesh_vertnum[k])
        return p + m.mesh_vert[a:a + n] @ R.T
    return None


class ContactMeter:
    def __init__(self, robot, needle_body='needle_baseLink'):
        self.robot = robot
        s = robot.solver
        self.m, self.d = s.mj_model, s.mj_data
        m = self.m
        self.tool_geoms = [g for g in range(m.ngeom) if 'tool_' in _body_name(m, g)]
        self.support_geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                              or any(k in _body_name(m, g) for k in SUPPORT_KEYS)]
        self.needle_geoms = [g for g in range(m.ngeom) if needle_body in _body_name(m, g)]
        self.pad = next((g for g in self.support_geoms if _body_name(m, g).endswith('tray_pad')), None)
        self.reset()

    def reset(self):
        self.max_contact_depth = 0.
        self.max_geom_depth = 0.
        self.max_contact_at = None
        self.max_geom_at = None
        self.ticks = 0
        self.tick_log = []
        self.tool_support_contacts = 0
        self.names = {g: _body_name(self.m, g) for g in self.tool_geoms}

    def _surface_top(self, xy):
        """Highest support top whose horizontal footprint contains xy (box supports) or ground."""
        m, d = self.m, self.d
        best = -np.inf; label = None
        for g in self.support_geoms:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                top = d.geom_xpos[g, 2]
            else:
                R = d.geom_xmat[g].reshape(3, 3)
                local = R.T @ (np.array([xy[0], xy[1], d.geom_xpos[g, 2]]) - d.geom_xpos[g])
                if abs(local[0]) > m.geom_size[g, 0] or abs(local[1]) > m.geom_size[g, 1]:
                    continue
                top = d.geom_xpos[g, 2] + float(np.abs(R[2]) @ m.geom_size[g])
            if top > best:
                best, label = top, _body_name(m, g)
        return best, label

    def tick(self, step=None):
        m, d = self.m, self.d
        self.ticks += 1
        row = {'step': step}
        # geometric clearance of the lowest vertex per tool geom
        lowest = {}
        for g in self.tool_geoms:
            v = _verts(m, d, g)
            if v is None:
                continue
            i = int(np.argmin(v[:, 2]))
            top, label = self._surface_top(v[i, :2])
            lowest[self.names[g]] = (float(v[i, 2] - top), label)
            depth = float(top - v[i, 2])
            if depth > self.max_geom_depth:
                self.max_geom_depth = depth; self.max_geom_at = (step, self.names[g], label)
        row['clearance'] = {k: round(v[0], 5) for k, v in lowest.items()}
        # contact depth
        tool = set(self.tool_geoms); sup = set(self.support_geoms)
        worst = 0.
        for c in d.contact:
            a, b = int(c.geom[0]), int(c.geom[1])
            if (a in tool and b in sup) or (b in tool and a in sup):
                self.tool_support_contacts += 1
                worst = max(worst, -float(c.dist))
                if -float(c.dist) > self.max_contact_depth:
                    self.max_contact_depth = -float(c.dist)
                    self.max_contact_at = (step, _body_name(m, a), _body_name(m, b))
        row['contact_depth'] = worst
        self.tick_log.append(row)
        return row

    def hook(self, step_getter):
        """Wrap robot.step so every physics tick is measured."""
        orig = self.robot.step

        def wrapped(*a, **k):
            r = orig(*a, **k)
            self.tick(step_getter())
            return r
        self.robot.step = wrapped

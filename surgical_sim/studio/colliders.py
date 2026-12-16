"""Rigid collision shapes as MPM colliders, and the tissue reaction applied back to the rigid bodies."""
from dataclasses import dataclass

import newton
import numpy as np
from scipy.spatial.transform import Rotation

from .deformable import BOX, CAPSULE, SPHERE, ColliderSet, MAX_COLLIDERS

STICKY = 1.2       # blade and grip-pad friction: high enough that a squeezed fold of tissue holds
SLIDE = .5


@dataclass
class ColliderDef:
    label: str
    body: int
    kind: int
    half: np.ndarray
    local_position: np.ndarray
    local_rotation: np.ndarray        # (3,3)
    friction: float
    tool: bool


def _obb(vertices):
    import trimesh
    to_origin, extents = trimesh.bounds.oriented_bounds(vertices)
    pose = np.linalg.inv(to_origin)
    return pose[:3, 3], pose[:3, :3], np.asarray(extents) / 2


def collect(rig, grip_friction=STICKY, slide_friction=SLIDE):
    """One collider per rigid collision shape on instruments and free assets (meshes become oriented boxes)."""
    model, builder = rig.robot.model, rig.robot.builder
    types, scales, bodies = model.shape_type.numpy(), model.shape_scale.numpy(), model.shape_body.numpy()
    flags, transforms = model.shape_flags.numpy(), model.shape_transform.numpy()
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    box, sphere, capsule = int(newton.GeoType.BOX), int(newton.GeoType.SPHERE), int(newton.GeoType.CAPSULE)
    mesh_types = (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH))
    jaw_friction = slide_friction if rig.instrument.jaw_locked else grip_friction
    defs = []
    for i in range(model.shape_count):
        body = int(bodies[i])
        if body < 0 or not flags[i] & collide:
            continue
        label = builder.body_label[body]
        tool = label.startswith(('psm/', 'psm2/'))
        if not (tool or label.startswith('asset')):
            continue
        base_p, base_q = transforms[i][:3], transforms[i][3:]
        base_r = Rotation.from_quat(base_q).as_matrix()
        kind, half, pos, rot = None, None, np.zeros(3), np.eye(3)
        if types[i] == box:
            kind, half = BOX, np.asarray(scales[i], float)
        elif types[i] == sphere:
            kind, half = SPHERE, np.array([scales[i][0], 0., 0.])
        elif types[i] == capsule:
            kind, half = CAPSULE, np.array([scales[i][0], scales[i][1], 0.])
        elif types[i] in mesh_types:
            vertices = np.asarray(model.shape_source[i].vertices, float) * scales[i]
            pos, rot, half = _obb(vertices)
            kind = BOX
        else:
            continue
        friction = jaw_friction if 'gripper' in label else (slide_friction if tool else .6)
        defs.append(ColliderDef(label + f'#{i}', body, kind, half, base_p + base_r @ pos, base_r @ rot, friction, tool))
    if len(defs) > MAX_COLLIDERS:
        # Keep every tool collider; thin out asset parts evenly rather than dropping whole assets.
        tools = [d for d in defs if d.tool]
        assets = [d for d in defs if not d.tool]
        room = MAX_COLLIDERS - len(tools)
        keep = np.linspace(0, len(assets) - 1, max(room, 0)).astype(int) if room > 0 else []
        defs = tools + [assets[k] for k in keep]
    return defs


class ColliderBank:
    """Instrument and asset colliders plus one grip pad per arm.

    The pad is the box enclosing both blades. Tissue inside it moves with the jaws, so the gripped tissue is held
    as a unit (like a solid block embedded in the tissue) instead of squeezing out through the gap.
    """
    def __init__(self, rig, defs=None):
        self.rig = rig
        self.defs = defs if defs is not None else collect(rig)
        self.com = rig.robot.model.body_com.numpy()
        self.pads = []
        for arm in range(len(rig.arms)):
            prefix = ('psm/', 'psm2/')[arm]
            jaws = [n for n, d in enumerate(self.defs) if 'gripper' in d.label and d.label.startswith(prefix)]
            if len(jaws) == 2 and not rig.instrument.jaw_locked:
                wrist = rig.robot.bodies[rig.arms[arm].prefix + '_tool_yaw_link']
                self.pads.append((jaws[0], jaws[1], len(self.defs)))
                self.defs.append(ColliderDef(prefix + 'grip_pad', wrist, BOX, np.zeros(3), np.zeros(3), np.eye(3), STICKY, True))
        self.centers = np.zeros((len(self.defs), 3))

    def snapshot(self):
        poses = self.rig.robot.state.body_q.numpy()
        velocities = self.rig.robot.state.body_qd.numpy()
        k = len(self.defs)
        kinds, half = np.zeros(k, int), np.zeros((k, 3))
        centers, rot_inv = np.zeros((k, 3)), np.zeros((k, 3, 3))
        lin, ang, mu = np.zeros((k, 3)), np.zeros((k, 3)), np.zeros(k)
        pad_slots = {n for _, _, n in self.pads}
        for n, d in enumerate(self.defs):
            if n in pad_slots:
                continue
            p = poses[d.body]
            R = Rotation.from_quat(p[3:]).as_matrix()
            com = p[:3] + R @ self.com[d.body]
            center = p[:3] + R @ d.local_position
            rot_inv[n] = (R @ d.local_rotation).T
            centers[n], kinds[n], half[n], mu[n] = center, d.kind, d.half, d.friction
            lin[n] = velocities[d.body, :3] + np.cross(velocities[d.body, 3:], center - com)
            ang[n] = velocities[d.body, 3:]
        for a, b, n in self.pads:
            ra = rot_inv[a].T                                   # blade A frame axes expressed in the world
            gap = abs(float((centers[b] - centers[a]) @ ra[:, 0]))
            inner = gap / 2 + half[a][0]                        # outer envelope of both blades: tissue inside moves with the jaws
            kinds[n], mu[n] = BOX, STICKY
            centers[n] = (centers[a] + centers[b]) / 2
            rot_inv[n] = rot_inv[a]
            half[n] = (inner, half[a][1], half[a][2])
            lin[n], ang[n] = (lin[a] + lin[b]) / 2, ang[a]
        self.centers = centers
        return ColliderSet(kinds, centers, rot_inv, half, lin, ang, mu)

    def wrenches(self, forces, smoothing, previous, max_acceleration=60.):
        """Sum collider forces into per-body wrenches about the COM, smoothed and bounded for stability."""
        poses = self.rig.robot.state.body_q.numpy()
        masses = self.rig.robot.model.body_mass.numpy()
        out = {}
        for n, d in enumerate(self.defs):
            f = forces['force'][n]
            if not np.any(f) and not np.any(forces['torque'][n]):
                continue
            p = poses[d.body]
            R = Rotation.from_quat(p[3:]).as_matrix()
            com = p[:3] + R @ self.com[d.body]
            center = self.centers[n]
            force = np.array(f, float)
            torque = forces['torque'][n] + np.cross(center - com, force)
            entry = out.setdefault(d.body, [np.zeros(3), np.zeros(3)])
            entry[0] += force
            entry[1] += torque
        result = {}
        for body, (force, torque) in out.items():
            limit = max_acceleration * 9.81 * max(masses[body], 1e-3) if not self._is_tool(body) else np.inf
            norm = np.linalg.norm(force)
            if norm > limit:
                scale = limit / norm
                force, torque = force * scale, torque * scale
            old = previous.get(body)
            if old is not None:
                force = smoothing * force + (1 - smoothing) * old[0]
                torque = smoothing * torque + (1 - smoothing) * old[1]
            result[body] = (force, torque)
        for body, old in previous.items():       # decay bodies that lost contact
            if body not in result:
                decayed = (old[0] * (1 - smoothing), old[1] * (1 - smoothing))
                if np.linalg.norm(decayed[0]) > 1e-4:
                    result[body] = decayed
        return result

    def _is_tool(self, body):
        return self.rig.body_names()[body].startswith(('psm/', 'psm2/'))

    def labels(self):
        return [d.label for d in self.defs]

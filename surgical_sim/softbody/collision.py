"""Source-compatible moving collision fields for the Warp MPM solver.

Adapted from SurRoL Dev MPM/sdf.py and MPM/mpm3d.py (MIT, Med-AIR@CUHK).
The source box distance is unsigned even inside the box. Sampled fields use
truncation toward zero, not interpolation. Rigid feedback is disabled upstream.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp


@wp.func
def source_box_distance(p: wp.vec3, size: wp.vec3):
    delta = wp.abs(p) - size * 0.5
    outside = wp.max(delta, wp.vec3(0.0))
    result = wp.length(outside)
    if delta[0] <= 0.0 and delta[1] <= 0.0 and delta[2] <= 0.0:
        result = wp.min(-delta[0], wp.min(-delta[1], -delta[2]))
    return result


@wp.kernel
def moving_fields(rotations: wp.array(dtype=wp.mat33), offsets: wp.array(dtype=wp.vec3),
                  dimensions: wp.array(dtype=wp.vec3), modes: wp.array(dtype=int),
                  centers: wp.array(dtype=wp.vec3), linear: wp.array(dtype=wp.vec3),
                  angular: wp.array(dtype=wp.vec3), samples: wp.array(dtype=float),
                  resolution: int, count: int, n: int, scale: float, base: wp.vec3,
                  sdf: wp.array(dtype=float), tags: wp.array(dtype=int),
                  velocities: wp.array(dtype=wp.vec3)):
    idx = wp.tid()
    p = wp.vec3(float(idx // (n*n)), float((idx // n) % n), float(idx % n)) / float(n)
    best = float(9999.0)
    tag = int(-1)
    t = resolution // 2
    for c in range(count):
        local = rotations[c] * p + offsets[c]
        distance = float(10000.0)
        if modes[c] == 1:
            distance = source_box_distance(local, dimensions[c])
        else:
            sample = local * float(t)
            if (sample[0] >= -float(t) and sample[0] < float(t) and
                sample[1] >= -float(t) and sample[1] < float(t) and
                sample[2] >= -float(t) and sample[2] < float(t)):
                i = int(sample[0]) + t
                j = int(sample[1]) + t
                k = int(sample[2]) + t
                distance = samples[(i*resolution+j)*resolution+k]
        if distance < best:
            best = distance
            if distance < 0.05:
                tag = c
    velocity = wp.vec3(0.0)
    if tag >= 0:
        velocity = linear[tag] + wp.cross(angular[tag], p*scale+base-centers[tag])
    sdf[idx] = best
    tags[idx] = tag
    velocities[idx] = velocity


@dataclass(frozen=True)
class Collider:
    """Snapshot in upstream coordinates; dimensions=None selects sampled SDF.

    inverse_rotation @ normalized_grid_position + inverse_offset matches the
    source query exactly. Velocity/center are world-space source values. The
    source does not divide velocity by display scale; that behavior is retained.
    """
    inverse_rotation: object
    inverse_offset: object
    center: object
    linear_velocity: object
    angular_velocity: object
    dimensions: object = None


class MovingCollisionField:
    def __init__(self, mpm, *, sampled_sdf=None, base=(0., 0., 0.), scale=1.):
        self.mpm = mpm
        self.base = np.asarray(base, dtype=np.float32)
        self.scale = float(scale)
        if self.base.shape != (3,) or not np.isfinite(self.base).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError('Expected finite base and positive scale')
        self.has_samples = sampled_sdf is not None
        data = np.zeros((2, 2, 2), np.float32) if sampled_sdf is None else np.asarray(sampled_sdf, dtype=np.float32)
        if data.ndim != 3 or len(set(data.shape)) != 1 or data.shape[0] < 2 or data.shape[0] % 2 or not np.isfinite(data).all():
            raise ValueError('Expected a finite, even-sized cubic sampled SDF')
        self.resolution = data.shape[0]
        self.samples = wp.array(data.reshape(-1), dtype=float, device=mpm.device)
        self.tags = wp.full(mpm.n**3, -1, dtype=int, device=mpm.device)

    def update(self, colliders):
        colliders = tuple(colliders)
        def values(name, shape):
            result = np.asarray([getattr(c, name) for c in colliders], dtype=np.float32).reshape((-1, *shape))
            if not np.isfinite(result).all():
                raise ValueError(f'Nonfinite {name}')
            return result
        rotations = values('inverse_rotation', (3, 3))
        offsets = values('inverse_offset', (3,))
        centers = values('center', (3,))
        linear = values('linear_velocity', (3,))
        angular = values('angular_velocity', (3,))
        dimensions = np.asarray([np.zeros(3) if c.dimensions is None else c.dimensions for c in colliders], dtype=np.float32).reshape((-1, 3))
        modes = np.asarray([int(c.dimensions is not None) for c in colliders], dtype=np.int32)
        if not np.isfinite(dimensions).all() or np.any(dimensions[modes == 1] <= 0):
            raise ValueError('Box dimensions must be positive and finite')
        if np.any(modes == 0) and not self.has_samples:
            raise ValueError('Sampled collider requires sampled_sdf')
        m = self.mpm
        inputs = [wp.array(a, dtype=d, device=m.device) for a, d in (
            (rotations, wp.mat33), (offsets, wp.vec3), (dimensions, wp.vec3),
            (modes, int), (centers, wp.vec3), (linear, wp.vec3), (angular, wp.vec3))]
        wp.launch(moving_fields, m.n**3, [*inputs, self.samples, self.resolution,
                  len(colliders), m.n, self.scale, wp.vec3(*self.base),
                  m.sdf, self.tags, m.collider_velocity], device=m.device)


@dataclass(frozen=True)
class NewtonCollider:
    """Bind a Newton body to a collision frame (xyzw quaternion, local offset).

    Specify the source inertial frame explicitly when it differs from Newton's
    body frame. Velocity is evaluated about Newton's actual center of mass.
    """
    body: int
    dimensions: object = None
    local_position: tuple = (0., 0., 0.)
    local_rotation: tuple = (0., 0., 0., 1.)


def newton_colliders(model, state, bindings, *, base=(0., 0., 0.)):
    """Read a Newton snapshot without changing rigid poses, velocities or forces."""
    poses = state.body_q.numpy()
    velocities = state.body_qd.numpy()
    coms = model.body_com.numpy()
    base = np.asarray(base)
    result = []
    for binding in bindings:
        body = binding.body
        if body < 0 or body >= len(poses):
            raise ValueError('Collider body index out of range')
        pose = poses[body]
        rotation = Rotation.from_quat(pose[3:])
        center = pose[:3] + rotation.apply(coms[body])
        origin = pose[:3] + rotation.apply(binding.local_position)
        inverse = (rotation * Rotation.from_quat(binding.local_rotation)).inv()
        result.append(Collider(inverse.as_matrix(), inverse.apply(base-origin), center,
                               velocities[body, :3], velocities[body, 3:], binding.dimensions))
    return result

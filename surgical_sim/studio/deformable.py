"""GPU MPM for interactive deformables: per-particle materials, plasticity, tearing and collider forces.

The structure follows the repository's Dev MPM port (quadratic B-spline APIC, Neo-Hookean Kirchhoff
stress, F update by the affine field), but works in world units so stress, mass and force come out in
the scene's own SI-like units (the scene is the repository's 5x scaled world). Differences from the port:

- per-particle Lame parameters, so assets with different materials share one grid;
- plasticity: principal stretches are clamped to 1 +/- yield, the remainder is absorbed (permanent bend/shear);
- tearing: a particle whose principal stretch exceeds its tear threshold is flagged damaged and keeps only
  a small residual stiffness (2%) with F reset, so load redistributes to its neighbours and cracks grow;
- signed-distance box/sphere/capsule colliders: tissue inside a collider moves with it, the surface layer has
  Coulomb friction (limit = friction x the normal impulse, so a static squeeze still grips);
- the impulse each collider receives is accumulated, giving contact force and torque on the instrument.

This is a continuum damage approximation, not fracture mechanics: a crack is a band of failed material on a
background grid, so very thin cracks smear over one grid cell and torn faces can re-contact. Two-way
force transfer to rigid bodies is applied by the caller from `pop_forces`.
"""
from dataclasses import dataclass

import numpy as np
import warp as wp

from surgical_sim.softbody.mpm import weight

BOX, SPHERE, CAPSULE = 0, 1, 2
MAX_COLLIDERS = 64
DAMAGED_STIFFNESS = .02


@wp.func
def collider_distance(p: wp.vec3, kind: int, half: wp.vec3):
    """Signed distance and outward normal (local frame): box (half extents), sphere (radius), capsule (z axis)."""
    sd = float(1.0e6)
    normal = wp.vec3(0.0, 0.0, 1.0)
    if kind == 0:
        q = wp.vec3(wp.abs(p[0]) - half[0], wp.abs(p[1]) - half[1], wp.abs(p[2]) - half[2])
        outside = wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
        out_len = wp.length(outside)
        if out_len > 0.0:
            sd = out_len
            normal = wp.vec3(wp.sign(p[0]) * outside[0], wp.sign(p[1]) * outside[1], wp.sign(p[2]) * outside[2]) / out_len
        else:
            axis = 0
            best = q[0]
            if q[1] > best:
                axis = 1
                best = q[1]
            if q[2] > best:
                axis = 2
                best = q[2]
            sd = best
            normal = wp.vec3(0.0, 0.0, 0.0)
            normal[axis] = wp.sign(p[axis])
            if p[axis] == 0.0:
                normal[axis] = 1.0
    if kind == 1:
        r = wp.length(p)
        sd = r - half[0]
        if r > 1.0e-9:
            normal = p / r
    if kind == 2:
        c = wp.vec3(0.0, 0.0, wp.clamp(p[2], -half[1], half[1]))
        d = p - c
        r = wp.length(d)
        sd = r - half[0]
        if r > 1.0e-9:
            normal = d / r
    return sd, normal


@wp.func
def near_collider(pos: wp.vec3, count: int, kinds: wp.array(dtype=int), centers: wp.array(dtype=wp.vec3),
                  rotations: wp.array(dtype=wp.mat33), halves: wp.array(dtype=wp.vec3), margin: float):
    """True within `margin` of any collider: crush/pinch strain next to the instrument does not tear tissue."""
    near = bool(False)
    for c in range(count):
        local = rotations[c] * (pos - centers[c])
        sd, n = collider_distance(local, kinds[c], halves[c])
        if sd < margin:
            near = True
    return near


@wp.kernel
def p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33),
        mu: wp.array(dtype=float), lam: wp.array(dtype=float), yield_stretch: wp.array(dtype=float),
        tear: wp.array(dtype=float), damage: wp.array(dtype=float),
        momentum: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
        origin: wp.vec3, inv_dx: float, n: int, dt: float, pmass: float, vol: float, residual: float,
        count: int, kinds: wp.array(dtype=int), centers: wp.array(dtype=wp.vec3), rotations: wp.array(dtype=wp.mat33),
        halves: wp.array(dtype=wp.vec3), protect: float):
    p = wp.tid()
    xp = (x[p] - origin) * inv_dx
    base = wp.vec3i(int(xp[0] - 0.5), int(xp[1] - 0.5), int(xp[2] - 0.5))
    fx = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    identity = wp.identity(n=3, dtype=float)
    fp = (identity + dt * C[p]) * F[p]
    U = wp.mat33()
    S = wp.vec3()
    V = wp.mat33()
    wp.svd3(fp, U, S, V)
    stiff = float(1.0)
    c = S
    if damage[p] > 0.5:
        stiff = residual
        fp = identity
        c = wp.vec3(1.0, 1.0, 1.0)
        U = identity
    elif tear[p] > 0.0 and S[0] > tear[p] and not near_collider(x[p], count, kinds, centers, rotations, halves, protect):
        damage[p] = 1.0
        stiff = residual
        fp = identity
        c = wp.vec3(1.0, 1.0, 1.0)
        U = identity
    else:
        lo = float(0.3)
        hi = float(3.2)
        if yield_stretch[p] > 0.0:
            lo = 1.0 - yield_stretch[p]
            hi = 1.0 + yield_stretch[p]
        c = wp.vec3(wp.clamp(S[0], lo, hi), wp.clamp(S[1], lo, hi), wp.clamp(S[2], lo, hi))
        if c[0] != S[0] or c[1] != S[1] or c[2] != S[2]:
            fp = U * wp.diag(c) * wp.transpose(V)
    F[p] = fp
    J = wp.max(c[0] * c[1] * c[2], 1.0e-6)
    ln_j = wp.log(J)
    m = mu[p] * stiff
    k = lam[p] * stiff
    # Principal Kirchhoff stresses of the compressible Neo-Hookean model (eigenvalues of mu (F F^T - I) + lambda ln J I).
    t0 = m * (c[0] * c[0] - 1.0) + k * ln_j
    t1 = m * (c[1] * c[1] - 1.0) + k * ln_j
    t2 = m * (c[2] * c[2] - 1.0) + k * ln_j
    stress = U * wp.diag(wp.vec3(t0, t1, t2)) * wp.transpose(U)
    stress = stress * (-dt * vol * 4.0 * inv_dx * inv_dx)
    affine = stress + pmass * C[p]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = base + wp.vec3i(i, j, k)
                if node[0] >= 0 and node[0] < n and node[1] >= 0 and node[1] < n and node[2] >= 0 and node[2] < n:
                    w = weight(fx[0], i) * weight(fx[1], j) * weight(fx[2], k)
                    dpos = (wp.vec3(float(i), float(j), float(k)) - fx) / inv_dx
                    idx = (node[0] * n + node[1]) * n + node[2]
                    wp.atomic_add(momentum, idx, w * (pmass * v[p] + affine * dpos))
                    wp.atomic_add(mass, idx, w * pmass)


@wp.kernel
def grid_update(momentum: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float), origin: wp.vec3, dx: float, n: int,
                dt: float, gravity: float, floor_z: float, floor_mu: float,
                count: int, kinds: wp.array(dtype=int), centers: wp.array(dtype=wp.vec3), rotations: wp.array(dtype=wp.mat33),
                halves: wp.array(dtype=wp.vec3), linear: wp.array(dtype=wp.vec3), angular: wp.array(dtype=wp.vec3),
                frictions: wp.array(dtype=float), band: float,
                impulse: wp.array(dtype=wp.vec3), torque_impulse: wp.array(dtype=wp.vec3),
                weighted_point: wp.array(dtype=wp.vec3), weight_sum: wp.array(dtype=float), node_count: wp.array(dtype=int)):
    idx = wp.tid()
    m = mass[idx]
    if m > 0.0:
        v = momentum[idx] / m + wp.vec3(0.0, 0.0, -dt * gravity)
        node = wp.vec3i(idx // (n * n), (idx // n) % n, idx % n)
        pos = origin + wp.vec3(float(node[0]), float(node[1]), float(node[2])) * dx
        if pos[2] < floor_z and v[2] < 0.0:
            vn = v[2]
            speed = wp.sqrt(v[0] * v[0] + v[1] * v[1])
            if speed > 1.0e-9:
                keep = wp.max(0.0, 1.0 - floor_mu * (-vn) / speed)
                v = wp.vec3(v[0] * keep, v[1] * keep, 0.0)
            else:
                v = wp.vec3(0.0, 0.0, 0.0)
        best = float(1.0e6)
        tag = int(-1)
        normal = wp.vec3(0.0, 0.0, 1.0)
        for c in range(count):
            local = rotations[c] * (pos - centers[c])
            sd, nl = collider_distance(local, kinds[c], halves[c])
            if sd < best:
                best = sd
                tag = c
                normal = wp.transpose(rotations[c]) * nl
        if tag >= 0 and best < band:
            before = v
            vc = linear[tag] + wp.cross(angular[tag], pos - centers[tag])
            rel = v - vc
            vn = wp.dot(rel, normal)
            if best < 0.0:
                v = vc                                   # inside the collider: moves with it
            elif vn < 0.0:
                # Surface layer: remove the inward relative velocity and apply Coulomb friction, whose limit is
                # friction x the normal impulse removed. A static squeeze therefore still holds tissue.
                tangent = rel - vn * normal
                speed = wp.length(tangent)
                keep = float(0.0)
                if speed > 1.0e-9:
                    keep = wp.max(0.0, 1.0 - frictions[tag] * (-vn) / speed)
                v = vc + tangent * keep
            dv = v - before
            j = -m * dv                                    # impulse on the collider
            wp.atomic_add(impulse, tag, j)
            wp.atomic_add(torque_impulse, tag, wp.cross(pos - centers[tag], j))
            mag = wp.length(j)
            wp.atomic_add(weighted_point, tag, pos * mag)
            wp.atomic_add(weight_sum, tag, mag)
            wp.atomic_add(node_count, tag, 1)
        for axis in range(3):
            if (node[axis] < 3 and v[axis] < 0.0) or (node[axis] > n - 3 and v[axis] > 0.0):
                v[axis] = 0.0
        momentum[idx] = v


@wp.kernel
def g2p(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), grid: wp.array(dtype=wp.vec3),
        damping: wp.array(dtype=float), origin: wp.vec3, inv_dx: float, n: int, dt: float):
    p = wp.tid()
    xp = (x[p] - origin) * inv_dx
    base = wp.vec3i(int(xp[0] - 0.5), int(xp[1] - 0.5), int(xp[2] - 0.5))
    fx = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    velocity = wp.vec3(0.0)
    affine = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = base + wp.vec3i(i, j, k)
                if node[0] >= 0 and node[0] < n and node[1] >= 0 and node[1] < n and node[2] >= 0 and node[2] < n:
                    w = weight(fx[0], i) * weight(fx[1], j) * weight(fx[2], k)
                    gv = grid[(node[0] * n + node[1]) * n + node[2]]
                    d = wp.vec3(float(i), float(j), float(k)) - fx
                    velocity += w * gv
                    affine += 4.0 * w * wp.outer(gv, d) * inv_dx
    # Viscous damping of both the particle velocity and its gradient, so rebound and internal vibration die out.
    keep = wp.max(0.0, 1.0 - damping[p] * dt)
    velocity = velocity * keep
    v[p] = velocity
    x[p] = x[p] + dt * velocity
    C[p] = affine * keep


@wp.kernel
def hold_pinned(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33),
                pinned: wp.array(dtype=int), rest: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    if pinned[p] != 0:
        x[p] = rest[p]
        v[p] = wp.vec3(0.0)
        C[p] = wp.mat33(0.0)


@wp.kernel
def stretch_metric(F: wp.array(dtype=wp.mat33), stretch: wp.array(dtype=float)):
    p = wp.tid()
    U = wp.mat33()
    S = wp.vec3()
    V = wp.mat33()
    wp.svd3(F[p], U, S, V)
    stretch[p] = wp.max(wp.abs(S[0] - 1.0), wp.abs(S[2] - 1.0))


@wp.kernel
def splat_surface(x: wp.array(dtype=wp.vec3), stretch: wp.array(dtype=float), damage: wp.array(dtype=float),
                  start: int, origin: wp.vec3, inv_dx: float, n: int, lo: wp.vec3i, dims: wp.vec3i,
                  pinned: wp.array(dtype=int), density: wp.array(dtype=float), strain: wp.array(dtype=float),
                  torn: wp.array(dtype=float), fixed: wp.array(dtype=float)):
    p = wp.tid() + start
    xp = (x[p] - origin) * inv_dx
    base = wp.vec3i(int(xp[0] - 0.5), int(xp[1] - 0.5), int(xp[2] - 0.5))
    fx = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = base + wp.vec3i(i, j, k) - lo
                if node[0] >= 0 and node[0] < dims[0] and node[1] >= 0 and node[1] < dims[1] and node[2] >= 0 and node[2] < dims[2]:
                    w = weight(fx[0], i) * weight(fx[1], j) * weight(fx[2], k)
                    idx = (node[0] * dims[1] + node[1]) * dims[2] + node[2]
                    if damage[p] > 0.5:
                        wp.atomic_add(torn, idx, w)
                    else:
                        wp.atomic_add(density, idx, w)
                        wp.atomic_add(strain, idx, w * stretch[p])
                        if pinned[p] != 0:
                            wp.atomic_add(fixed, idx, w)


@dataclass
class AssetParticles:
    name: str
    positions: np.ndarray
    pinned: np.ndarray
    young: float
    poisson: float
    yield_stretch: float = 0.
    tear_stretch: float = 0.
    damping: float = 0.
    start: int = 0
    count: int = 0


@dataclass
class ColliderSet:
    """World-space collider snapshot (numpy). rotation maps world offsets into the collider frame."""
    kinds: np.ndarray
    centers: np.ndarray
    rotations: np.ndarray
    halves: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    frictions: np.ndarray

    @property
    def count(self):
        return len(self.kinds)


class StudioMPM:
    def __init__(self, origin, *, n=96, size=.64, floor_z, device='cuda:0', density=1000., gravity=9.8,
                 floor_friction=.3, ppc=8, cfl=.4):
        if n < 16 or size <= 0 or ppc not in (1, 8, 27):
            raise ValueError('Invalid MPM domain')
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()
        self.origin = np.asarray(origin, np.float32)
        self.n, self.size, self.dx = n, size, size / n
        self.floor_z, self.density, self.gravity, self.floor_friction = float(floor_z), density, gravity, floor_friction
        self.device, self.cfl, self.ppc = device, cfl, ppc
        self.per_axis = round(ppc ** (1 / 3))
        self.spacing = self.dx / self.per_axis
        self.vol = self.spacing ** 3
        self.pmass = self.vol * density
        self.assets = []
        self.band = .75 * self.dx
        self.protect = 2.5 * self.dx
        self.time = 0.
        self.ready = False

    # ---- construction ----------------------------------------------------
    def add_asset(self, name, positions, material, pinned=None):
        positions = np.asarray(positions, np.float32)
        low, high = self.origin + 3 * self.dx, self.origin + (self.n - 3) * self.dx
        if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or not np.isfinite(positions).all():
            raise ValueError(f'{name}: expected finite particles (N,3)')
        if np.any(positions < low) or np.any(positions > high):
            raise ValueError(f'{name}: particles leave the simulation domain; move or shrink the asset')
        pinned = np.zeros(len(positions), bool) if pinned is None else np.asarray(pinned, bool)
        if pinned.shape != (len(positions),):
            raise ValueError(f'{name}: pinned mask must match the particles')
        self.assets.append(AssetParticles(name, positions, pinned, material.young, material.poisson, material.yield_stretch,
                                          material.tear_stretch, material.damping))

    def finalize(self):
        """Upload all assets. dt follows the stiffest material's wave speed (CFL)."""
        if not self.assets:
            self.ready = False
            return
        counts = [len(a.positions) for a in self.assets]
        offsets = np.r_[0, np.cumsum(counts)]
        for a, s, c in zip(self.assets, offsets[:-1], counts):
            a.start, a.count = int(s), int(c)
        total = int(offsets[-1])
        d = self.device
        positions = np.concatenate([a.positions for a in self.assets])
        mu = np.concatenate([np.full(a.count, a.young / (2 * (1 + a.poisson))) for a in self.assets]).astype(np.float32)
        lam = np.concatenate([np.full(a.count, a.young * a.poisson / ((1 + a.poisson) * (1 - 2 * a.poisson)))
                              for a in self.assets]).astype(np.float32)
        self.yield_arr = wp.array(np.concatenate([np.full(a.count, a.yield_stretch) for a in self.assets]).astype(np.float32), dtype=float, device=d)
        self.tear_arr = wp.array(np.concatenate([np.full(a.count, a.tear_stretch) for a in self.assets]).astype(np.float32), dtype=float, device=d)
        self.mu, self.lam = wp.array(mu, dtype=float, device=d), wp.array(lam, dtype=float, device=d)
        self.x = wp.array(positions, dtype=wp.vec3, device=d)
        self.v = wp.zeros(total, dtype=wp.vec3, device=d)
        self.C = wp.zeros(total, dtype=wp.mat33, device=d)
        self.F = wp.array(np.tile(np.eye(3, dtype=np.float32), (total, 1, 1)), dtype=wp.mat33, device=d)
        self.damage = wp.zeros(total, dtype=float, device=d)
        self.damping_arr = wp.array(np.concatenate([np.full(a.count, a.damping) for a in self.assets]).astype(np.float32), dtype=float, device=d)
        self.pinned = wp.array(np.concatenate([a.pinned for a in self.assets]).astype(np.int32), dtype=int, device=d)
        self.any_pinned = bool(self.pinned.numpy().any())
        self.stretch = wp.zeros(total, dtype=float, device=d)
        self.rest_gpu = wp.array(positions, dtype=wp.vec3, device=d)
        self.rest = positions.copy()
        n3 = self.n ** 3
        self.grid_v = wp.zeros(n3, dtype=wp.vec3, device=d)
        self.grid_m = wp.zeros(n3, dtype=float, device=d)
        speed = float(np.max(np.sqrt((lam + 2 * mu) / self.density)))
        self.dt = float(min(5e-4, self.cfl * self.dx / speed))
        self.total = total
        self._alloc_colliders()
        self.ready = True

    def _alloc_colliders(self):
        d, k = self.device, MAX_COLLIDERS
        self.c_kinds = wp.zeros(k, dtype=int, device=d)
        self.c_centers = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_rot = wp.zeros(k, dtype=wp.mat33, device=d)
        self.c_half = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_lin = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_ang = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_mu = wp.zeros(k, dtype=float, device=d)
        self.c_impulse = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_torque = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_point = wp.zeros(k, dtype=wp.vec3, device=d)
        self.c_weight = wp.zeros(k, dtype=float, device=d)
        self.c_nodes = wp.zeros(k, dtype=int, device=d)
        self.c_count = 0
        self._impulse_time = 0.

    def reset(self):
        """Restore every particle to its rest state (undoes plastic flow and tears)."""
        if not self.ready:
            return
        self.x.assign(self.rest)
        self.v.zero_()
        self.C.zero_()
        self.F.assign(np.tile(np.eye(3, dtype=np.float32), (self.total, 1, 1)))
        self.damage.zero_()
        self.grid_v.zero_()
        self.grid_m.zero_()
        self.pop_forces()

    # ---- stepping ---------------------------------------------------------
    def set_colliders(self, colliders):
        if colliders.count > MAX_COLLIDERS:
            raise ValueError(f'At most {MAX_COLLIDERS} colliders')
        k = colliders.count
        self.c_count = k
        if not k:
            return
        def put(arr, values, dtype):
            full = arr.numpy()
            full[:k] = np.asarray(values, dtype)
            arr.assign(full)
        put(self.c_kinds, colliders.kinds, np.int32)
        put(self.c_centers, colliders.centers, np.float32)
        put(self.c_rot, colliders.rotations, np.float32)
        put(self.c_half, colliders.halves, np.float32)
        put(self.c_lin, colliders.linear, np.float32)
        put(self.c_ang, colliders.angular, np.float32)
        put(self.c_mu, colliders.frictions, np.float32)

    def step(self, seconds):
        """Advance by `seconds` of simulated time using CFL-limited substeps. Returns the substep count."""
        if not self.ready:
            return 0
        steps = max(1, int(np.ceil(seconds / self.dt)))
        dt = seconds / steps
        inv_dx, d = 1. / self.dx, self.device
        origin = wp.vec3(*self.origin)
        for _ in range(steps):
            self.grid_v.zero_()
            self.grid_m.zero_()
            wp.launch(p2g, self.total, [self.x, self.v, self.C, self.F, self.mu, self.lam, self.yield_arr, self.tear_arr,
                                        self.damage, self.grid_v, self.grid_m, origin, inv_dx, self.n, dt, self.pmass,
                                        self.vol, DAMAGED_STIFFNESS,
                                        self.c_count, self.c_kinds, self.c_centers, self.c_rot, self.c_half, self.protect], device=d)
            wp.launch(grid_update, self.n ** 3, [self.grid_v, self.grid_m, origin, self.dx, self.n, dt, self.gravity,
                                                 self.floor_z, self.floor_friction, self.c_count, self.c_kinds, self.c_centers,
                                                 self.c_rot, self.c_half, self.c_lin, self.c_ang, self.c_mu, self.band,
                                                 self.c_impulse, self.c_torque, self.c_point, self.c_weight, self.c_nodes], device=d)
            wp.launch(g2p, self.total, [self.x, self.v, self.C, self.grid_v, self.damping_arr, origin, inv_dx, self.n, dt], device=d)
            if self.any_pinned:
                wp.launch(hold_pinned, self.total, [self.x, self.v, self.C, self.pinned, self.rest_gpu], device=d)
        self._impulse_time += seconds
        self.time += seconds
        return steps

    def pop_forces(self):
        """Average force/torque on each collider since the last call (sim N, N*m), plus contact point and node count."""
        t = max(self._impulse_time, 1e-9)
        k = self.c_count
        out = {'force': (self.c_impulse.numpy()[:k] / t), 'torque': (self.c_torque.numpy()[:k] / t),
               'nodes': self.c_nodes.numpy()[:k].copy()}
        weights = self.c_weight.numpy()[:k]
        out['point'] = np.where(weights[:, None] > 0, self.c_point.numpy()[:k] / np.maximum(weights, 1e-30)[:, None], 0.)
        for arr in (self.c_impulse, self.c_torque, self.c_point):
            arr.zero_()
        self.c_weight.zero_()
        self.c_nodes.zero_()
        self._impulse_time = 0.
        return out

    # ---- readout ----------------------------------------------------------
    def particle_positions(self):
        return self.x.numpy()

    def surfaces(self, level=None):
        """Per-asset isosurface mesh with vertex strain and local tear markers, plus asset statistics."""
        from skimage.measure import marching_cubes
        from scipy.ndimage import map_coordinates
        if not self.ready:
            return []
        wp.launch(stretch_metric, self.total, [self.F, self.stretch], device=self.device)
        positions = self.x.numpy()
        damage = self.damage.numpy()
        stretch = self.stretch.numpy()
        level = .45 * self.ppc ** (1 / 3) if level is None else level
        results = []
        for a in self.assets:
            sl = slice(a.start, a.start + a.count)
            p = positions[sl]
            lo = np.maximum(np.floor((p.min(axis=0) - self.origin) / self.dx).astype(int) - 3, 0)
            hi = np.minimum(np.ceil((p.max(axis=0) - self.origin) / self.dx).astype(int) + 4, self.n)
            dims = hi - lo
            size = int(np.prod(dims))
            density = wp.zeros(size, dtype=float, device=self.device)
            strain = wp.zeros(size, dtype=float, device=self.device)
            torn = wp.zeros(size, dtype=float, device=self.device)
            fixed = wp.zeros(size, dtype=float, device=self.device)
            wp.launch(splat_surface, a.count, [self.x, self.stretch, self.damage, a.start, wp.vec3(*self.origin), 1. / self.dx,
                                               self.n, wp.vec3i(*lo), wp.vec3i(*dims), self.pinned, density, strain, torn, fixed], device=self.device)
            dens = density.numpy().reshape(dims)
            stats = {'name': a.name, 'particles': a.count, 'damaged': float(damage[sl].mean()),
                     'max_stretch': float(stretch[sl].max() + 1.), 'mean_stretch': float(stretch[sl].mean() + 1.)}
            if dens.max() <= level:
                results.append({'name': a.name, 'vertices': np.empty((0, 3), np.float32), 'faces': np.empty((0, 3), np.uint32),
                                'normals': np.empty((0, 3), np.float32), 'strain': np.empty(0, np.float32),
                                'torn': np.empty(0, np.float32), 'fixed': np.empty(0, np.float32), 'stats': stats})
                continue
            verts, faces, normals, _ = marching_cubes(dens, level, gradient_direction='ascent')
            ratio = np.divide(strain.numpy().reshape(dims), dens, out=np.zeros(dims, np.float32), where=dens > 1e-3)
            torn_field = torn.numpy().reshape(dims)
            coords = verts.T
            vs = map_coordinates(ratio, coords, order=1, mode='nearest')
            vt = map_coordinates(torn_field, coords, order=1, mode='nearest')
            vf = map_coordinates(np.divide(fixed.numpy().reshape(dims), dens, out=np.zeros(dims, np.float32), where=dens > 1e-3), coords, order=1, mode='nearest')
            world = (verts + lo) * self.dx + self.origin
            results.append({'name': a.name, 'vertices': world.astype(np.float32), 'faces': faces.astype(np.uint32),
                            'normals': normals.astype(np.float32), 'strain': vs.astype(np.float32),
                            'torn': vt.astype(np.float32), 'fixed': vf.astype(np.float32), 'stats': stats})
        return results

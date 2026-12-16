"""Particle clouds for deformable assets: jittered lattices inside primitives or voxelised meshes."""
import numpy as np
from scipy.spatial.transform import Rotation

from surgical_sim.assets import asset_path


def lattice(low, high, spacing, rng, jitter=.2):
    axes = [np.arange(l + spacing / 2, h, spacing) for l, h in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    return grid + rng.uniform(-jitter, jitter, grid.shape) * spacing


def primitive_points(kind, size, spacing, rng):
    """Particles centred on the origin (z from 0 upward for resting shapes). Sizes are full extents (metres)."""
    if kind in ('block', 'sheet', 'strip'):
        sx, sy, sz = size
        pts = lattice((-sx / 2, -sy / 2, 0.), (sx / 2, sy / 2, sz), spacing, rng)
    elif kind == 'sphere':
        r = size[0] / 2
        pts = lattice((-r, -r, 0.), (r, r, 2 * r), spacing, rng)
        pts = pts[np.linalg.norm(pts - [0, 0, r], axis=1) <= r]
    elif kind == 'cylinder':
        r, length = size[0] / 2, size[1]
        pts = lattice((-length / 2, -r, 0.), (length / 2, r, 2 * r), spacing, rng)
        pts = pts[np.hypot(pts[:, 1], pts[:, 2] - r) <= r]
    else:
        raise ValueError(f'No particle sampler for {kind}')
    return pts


def mesh_points(urdf_relative, source, scale, spacing, rng):
    """Voxelise the first visual mesh of a URDF (scaled) and fill it with particles; base rests on z=0."""
    import trimesh
    import xml.etree.ElementTree as ET
    path = asset_path(urdf_relative, source)
    visual = ET.parse(path).getroot().find('.//visual/geometry/mesh')
    mesh_path = (path.parent / visual.get('filename')).resolve()
    mesh_scale = np.fromstring(visual.get('scale', '1 1 1'), sep=' ') * scale
    mesh = trimesh.load(mesh_path, force='mesh', process=False, skip_materials=True)
    mesh.apply_scale(mesh_scale)
    mesh.apply_translation(-mesh.bounds[0] - [(mesh.bounds[1][0] - mesh.bounds[0][0]) / 2, (mesh.bounds[1][1] - mesh.bounds[0][1]) / 2, 0])
    # Voxelise at a coarser pitch so small holes in a non-watertight mesh are sealed, close any remaining gaps,
    # fill the interior, then sample the particle lattice inside that solid.
    from scipy import ndimage
    pitch = max(4 * spacing, 1e-3)
    shell = mesh.voxelized(pitch)
    grid = ndimage.binary_closing(np.pad(shell.matrix, 2), iterations=1)
    solid = ndimage.binary_fill_holes(grid)[2:-2, 2:-2, 2:-2]
    solid |= shell.matrix
    low = shell.indices_to_points(np.zeros(3, int)) - pitch / 2
    lattice_points = lattice(low, low + np.array(solid.shape) * pitch, spacing, rng, jitter=0.)
    index = np.floor((lattice_points - low) / pitch).astype(int)
    inside = np.all((index >= 0) & (index < solid.shape), axis=1)
    keep = np.zeros(len(lattice_points), bool)
    keep[inside] = solid[tuple(index[inside].T)]
    pts = lattice_points[keep]
    if not len(pts):
        raise ValueError(f'{urdf_relative}: voxelisation produced no interior particles at spacing {spacing:.4f}')
    return pts + rng.uniform(-.2, .2, pts.shape) * spacing


def place(points, center_xy, floor_z, yaw, lift):
    """Rotate about the vertical axis through the footprint centre and rest the cloud above the floor."""
    pts = np.asarray(points, float).copy()
    pts[:, :2] = pts[:, :2] @ Rotation.from_euler('z', yaw).as_matrix()[:2, :2].T
    pts[:, 0] += center_xy[0]
    pts[:, 1] += center_xy[1]
    pts[:, 2] += floor_z + lift - pts[:, 2].min()
    return pts

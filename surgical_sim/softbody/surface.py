"""SurRoL Dev get_mesh: mass isosurface with ascent marching-cubes winding.

Source MIT copyright: Med-AIR@CUHK; see licenses/surrol-MIT.txt.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TissueSurface:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    deformation: np.ndarray | None = None


def reconstruct_surface(mpm, *, smooth_scale=.2, base=(0., 0., 0.), scale=1., with_deformation=False):
    """Reconstruct the last P2G mass grid; do not advance or mutate simulation.

    The grid precedes the final G2P particle update, exactly as in SurRoL's
    get_mesh. Empty/constant fields return an empty surface instead of raising.
    """
    from skimage.measure import marching_cubes
    base = np.asarray(base, dtype=np.float32)
    if (base.shape != (3,) or not np.isfinite(base).all() or
            not np.isfinite(scale) or scale <= 0 or not 0 < smooth_scale < 1):
        raise ValueError('Expected finite base, positive scale and 0 < smooth_scale < 1')
    mass = mpm.grid_m.numpy().reshape((mpm.n,)*3)
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError('Expected finite nonnegative grid mass')
    low, high = mass.min(), mass.max()
    if high == low:
        return TissueSurface(np.empty((0,3), np.float32), np.empty((0,3), np.int32), np.empty((0,3), np.float32), np.empty(0,np.float32) if with_deformation else None)
    level = low+(high-low)*smooth_scale
    vertices, faces, normals, _ = marching_cubes(mass, level, gradient_direction='ascent')
    deformation=None
    if with_deformation:
        from .deformation import source_deformation
        deformation=source_deformation(mpm,vertices)
    vertices = vertices / mpm.n * scale + base
    return TissueSurface(vertices, faces, normals, deformation)

"""Particle initialization from SurRoL Dev MPM/mpm3d.py (MIT, Med-AIR@CUHK).

NumPy supplies reproducible random numbers instead of Taichi's device RNG.
The cube distribution and model offsets/subsampling follow the pinned source;
bitwise correspondence to Taichi random samples is not claimed.
"""
import operator
from pathlib import Path

import numpy as np


def source_particles(model=None, *, count=24000, seed=None):
    """Return normalized source particles without modifying a supplied model.

    A model is a finite numeric (N,3) array or an allow_pickle=False NPY path.
    Models receive source offsets (+.1, 0, +.01), then are sampled without
    replacement. None samples the source box [.1,.4) × [.2,.5) × [.05,.1).
    """
    count = operator.index(count)
    if count <= 0:
        raise ValueError('Particle count must be positive')
    rng = np.random.RandomState(seed)
    if model is None:
        return (rng.uniform(size=(count, 3)) * [.3, .3, .05] + [.1, .2, .05]).astype(np.float32)
    if isinstance(model, (str, Path)):
        model = np.load(model, allow_pickle=False)
    points = np.asarray(model)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in 'fiu' or not np.isfinite(points).all():
        raise ValueError('Expected a finite numeric particle model (N,3)')
    if len(points) < count:
        raise ValueError('Source samples without replacement: model has fewer particles than requested')
    points = points.astype(points.dtype if points.dtype.kind == 'f' else np.float64, copy=True)
    points[:, 0] += .1
    points[:, 2] += .01
    return points[rng.choice(len(points), size=count, replace=False)].astype(np.float32)

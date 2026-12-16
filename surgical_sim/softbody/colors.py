"""Pinned Dev deformation-to-color formula (MIT, Med-AIR@CUHK).

The source maps 1 - (value - 300) / 3300 through Matplotlib's YlGnBu map.
Values are visualization scalars, not physical strain or volume ratios.
"""
import numpy as np


def source_deformation_colors(values):
    from matplotlib import colormaps
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=1 or not np.isfinite(values).all():
        raise ValueError('Expected finite per-vertex deformation values')
    return colormaps['YlGnBu'](1.-(values-300.)/3300.)

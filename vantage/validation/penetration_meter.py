"""Signed-distance helpers for jaw collision boxes against particle or point sets (used by the GrapePeel meter).

Jaw collision geometry = the box shapes flagged as collision shapes on the gripper bodies of a Newton model. Units are those of
the model passed in. `sd_box` returns the signed distance from points to oriented boxes: negative inside, positive outside,
and the distance to the nearest face when inside.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def box_shapes(m):
    """Indices of the model's box shapes that are collision shapes (flag bit 4) attached to a body."""
    t = m.shape_type.numpy(); f = m.shape_flags.numpy(); b = m.shape_body.numpy()
    return [i for i in range(m.shape_count) if t[i] == 7 and (f[i] & 4) and b[i] >= 0]


def sd_box(p, xf, half):
    """Signed distance of points `p` (N,3) to the oriented box with pose `xf` (position xyz + quaternion xyzw) and half extents `half`."""
    R = Rotation.from_quat(xf[3:]); q = R.inv().apply(p - xf[:3]); d = np.abs(q) - half
    out = np.linalg.norm(np.maximum(d, 0), axis=1)
    return np.where((d < 0).all(1), d.max(1), out)


def world_xf(bq, sx):
    """World pose of a shape: body pose `bq` (xyz + quaternion xyzw) composed with the shape's local transform `sx`."""
    R = Rotation.from_quat(bq[3:]); return np.r_[bq[:3] + R.apply(sx[:3]), (R * Rotation.from_quat(sx[3:])).as_quat()]

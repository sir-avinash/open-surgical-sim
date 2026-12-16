"""Fixed prior knowledge of object and tool geometry (scene units; 1 unit = 200 mm real). Copied, not imported, from
the asset files so that the controller has no import path into the simulator."""
import numpy as np

# needle_40mm.urdf x NEEDLE_SCALE 2.1: open 180 deg arc; arc parameter a in [-90 (sharp tip), +90 (blunt end)],
# centreline point in the needle frame R*(-cos a, sin a, 0).
NEEDLE_R = 0.042
NEEDLE_WIRE_R = 0.00105            # collision wire radius (what grasps and the ring see)
NEEDLE_VISUAL_R = 3 * 0.00105      # the renderer's thickened visual tube

# ring_cyl.obj x 0.03: torus, major radius .0176, tube semi-axes .0025 (radial) and .0034 (along the hole axis).
RING_R = 0.0176
RING_TUBE_RADIAL = 0.0025
RING_TUBE_AXIAL = 0.0034
RING_HOLE_R = 0.01425              # collision opening
RING_OUTER_R = 0.0201
RING_THICK = 0.0076

# PSM tool (psm.urdf x 5): tool tip = yaw-link origin + 0.051 * yaw-link +y; the jaws open about yaw-link z,
# jaw gap axis = yaw-link +x.
JAW_LENGTH = 0.051
JAW_OCCLUDE_R = 0.0065
WRIST_OCCLUDE_R = 0.014


def arc_local(a_deg):
    a = np.radians(np.asarray(a_deg, float))
    return NEEDLE_R * np.stack([-np.cos(a), np.sin(a), np.zeros_like(a)], -1)


def arc_tangent_local(a_deg):
    """Unit tangent in the direction of increasing a."""
    a = np.radians(np.asarray(a_deg, float))
    return np.stack([np.sin(a), np.cos(a), np.zeros_like(a)], -1)

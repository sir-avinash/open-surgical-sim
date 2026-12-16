"""Measured source needle contact envelope for the coupled CPU solver."""
import numpy as np
from .coupled_motor import CoupledContactMotor


def source_needle_motor(robot):
    """Coupled motor with the measured Dev needle convex-mesh envelope.

    Bullet's 0.001 margin is in simulation units (0.2 mm SI at scale five).
    MuJoCo caches a per-body broad-phase margin separately from geom margins.
    Both detection bounds and the physical contact-surface offset are needed.
    """
    import mujoco
    controller=CoupledContactMotor(robot)
    m=robot.solver.mj_model
    body=m.body('needle_baseLink').id
    geoms=np.flatnonzero((m.geom_bodyid==body)&((m.geom_contype!=0)|(m.geom_conaffinity!=0)))
    if not len(geoms) or np.any(m.geom_type[geoms]!=int(mujoco.mjtGeom.mjGEOM_MESH)):
        raise ValueError('Expected source needle collision meshes')
    m.geom_margin[geoms]=.001
    m.body_margin[body]=float(np.max(m.geom_margin[m.geom_bodyid==body]))
    controller.surface_margins[geoms]=.001
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)|int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    return controller

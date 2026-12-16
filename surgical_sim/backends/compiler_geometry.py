"""Auxiliary compiler representation for source zero-size boxes.

Newton retains the authored geometry. Proxies exist only in the auxiliary
MuJoCo model, whose native contact generation must never be used.
"""
import mujoco
import newton
import numpy as np


def solver_with_zero_box_proxies(model,**options):
    if options.get('use_mujoco_contacts') is not False:
        raise ValueError('Zero-box compiler proxies require Newton contact generation')
    if options.get('use_mujoco_cpu',False):
        raise ValueError('Zero-box compiler proxies require the Warp integration path')
    original=model.shape_scale.numpy().copy()
    mask=(model.shape_type.numpy()==newton.GeoType.BOX)&np.all(original==0,axis=1)
    proxy=original.copy();proxy[mask]=1e-6
    try:
        model.shape_scale.assign(proxy)
        solver=newton.solvers.SolverMuJoCo(model,**options)
    finally:model.shape_scale.assign(original)
    # Keep auxiliary CPU mass/Jacobian queries from detecting proxy contacts.
    # The Warp model still receives real contacts from Newton's geometry.
    solver.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    return solver,np.flatnonzero(mask).tolist()

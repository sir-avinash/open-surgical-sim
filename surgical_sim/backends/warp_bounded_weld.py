"""Experimental capped attachment using CPU auxiliary dynamics and Warp integration.

Rows are solved separately from contact response. Loaded source equivalence is
not established; no body pose or velocity is written by this controller.
"""
import mujoco
from .bounded_weld import BoundedWeld


class WarpBoundedWeld(BoundedWeld):
    supports_newton_contacts=True
    solver_requirement='WarpBoundedWeld requires CPU MuJoCo Warp with an explicit Newton contact backend or profile'

    def supports_solver(self,robot):
        return (not robot.solver.use_mujoco_cpu and robot.model.device.is_cpu
                and (getattr(robot, 'contact_profile', None) is not None
                     or getattr(robot, 'contact_backend', None) == 'newton'))

    def _synchronize(self):
        # Auxiliary native contacts would use the planar-mesh compiler shim,
        # not the actual Newton collision geometry. Disable them explicitly.
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        super()._synchronize()

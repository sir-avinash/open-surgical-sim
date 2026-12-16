"""Experimental force-limited unloaded-response motor for MuJoCo Warp on CPU.

Native MuJoCo is used only for a synchronized auxiliary mass matrix and bias
forces. Newton/MuJoCo Warp owns integration and contacts. Contact reaction
compensation is deliberately absent; loaded grasp parity is not established.
"""
import mujoco
import numpy as np
from .source_motor import SourceResponseMotor


class WarpResponseMotor(SourceResponseMotor):
    solver_requirement="Warp response motor requires a CPU MuJoCo Warp robot with an explicit contact profile"
    def supports_solver(self,robot):
        return (not robot.solver.use_mujoco_cpu and robot.model.device.is_cpu
                and robot.contact_profile is not None)

    def configure_actuators(self):
        robot=self.robot
        # Only the controlled robot joints lose their native PD actuators;
        # other scene robots (e.g. the ECM) keep their configured drives.
        joints={self.model.joint(robot.native_joint_names[name]).id for name in robot.coordinates}
        self.disabled_actuators=np.flatnonzero(np.isin(self.model.actuator_trnid[:,0],list(joints)))
        self.model.actuator_gainprm[self.disabled_actuators]=0.
        self.model.actuator_biasprm[self.disabled_actuators]=0.
        for field in ('actuator_gainprm','actuator_biasprm'):
            target=getattr(robot.solver.mjw_model,field);values=target.numpy()
            values[...,self.disabled_actuators,:]=0.;target.assign(values)
        # Auxiliary dynamics must never use the compiler's artificial planar
        # mesh vertices to generate contact reactions.
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        active=robot.solver.mjw_data.eq_active.numpy()
        controlled_equalities=(self.model.eq_type==2)&np.isin(self.model.eq_obj1id,list(joints))
        active[...,controlled_equalities]=False
        robot.solver.mjw_data.eq_active.assign(active)

    def contact_reaction(self):
        return np.zeros(self.model.nv)

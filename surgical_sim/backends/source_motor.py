"""Experimental CPU motor matching the measured unloaded SurRoL response.

Bullet's default position motors reduce error by 0.1 each 1/240 s tick.
This prototype realizes that response using inverse-dynamics torques in Newton.
Solved contact reactions are compensated before clipping the motor torque.
This is NOT Bullet's simultaneous motor/contact constraint solve. Loaded
trajectory parity and GPU support remain unverified. No body is teleported.
"""
import numpy as np
import mujoco


class SourceResponseMotor:
    solver_requirement="Source-response motor requires native MuJoCo CPU; MuJoCo Warp integration is pending"
    def __init__(self,robot,arm_force_limit=100000.):
        if not self.supports_solver(robot):
            raise ValueError(self.solver_requirement)
        if robot.motor_controller is not None:
            raise ValueError('Robot already has a motor controller')
        if arm_force_limit is not None and (not np.isfinite(arm_force_limit) or arm_force_limit<0):
            raise ValueError('Expected a nonnegative arm motor force limit')
        self.robot=robot
        self.model=robot.solver.mj_model
        self.data=robot.solver.mj_data
        self.mass=np.zeros((self.model.nv,self.model.nv))
        self.mapping=[]
        for name,q in robot.coordinates.items():
            j=self.model.joint(robot.native_joint_names[name]).id
            d=robot.builder.joint_qd_start[robot.joints[name]]
            # Source move_joint omits forces: Bullet 3.2.7 defaults to 100000,
            # independently of URDF effort. Jaw commands explicitly use 2.
            # None retains the historical URDF-cap diagnostic mode.
            limit=2. if 'gripper' in name else (robot.builder.joint_effort_limit[d] if arm_force_limit is None else arm_force_limit)
            self.mapping.append((q,d,int(self.model.jnt_qposadr[j]),int(self.model.jnt_dofadr[j]),limit))
        # Inverse-dynamics torque is the only motor force in this mode.
        self.configure_actuators()
        # Original Arm.__init__ does not call its optional constraint setup.
        self.data.eq_active[self.model.eq_type==2]=False
        self.last_force=np.zeros(robot.model.joint_dof_count)
        self.peak_force=np.zeros_like(self.last_force)
        robot.motor_controller=self

    def supports_solver(self,robot):return robot.solver.use_mujoco_cpu

    def configure_actuators(self):
        self.model.actuator_gainprm[:]=0.
        self.model.actuator_biasprm[:]=0.

    def contact_reaction(self):return self.data.qfrc_constraint

    def apply(self,dt):
        robot=self.robot
        robot.solver._update_mjc_data(self.data,robot.model,robot.state)
        mujoco.mj_forward(self.model,self.data)
        mujoco.mj_fullM(self.model,self.mass,self.data.qM)
        alpha=1.-.9**(dt*240.)
        acceleration=np.zeros(self.model.nv)
        for q,d,nq,nd,limit in self.mapping:
            velocity=alpha*(robot.target[q]-self.data.qpos[nq])/dt
            acceleration[nd]=(velocity-self.data.qvel[nd])/dt
        # The unloaded effective inertia alone underestimates the torque when
        # a jaw bears against the needle. Account for the native solver's
        # current reaction; the subsequent solver step still computes contacts.
        force=self.mass@acceleration+self.data.qfrc_bias-self.contact_reaction()
        self.last_force.fill(0.)
        for q,d,nq,nd,limit in self.mapping:
            self.last_force[d]=np.clip(force[nd],-limit,limit)
        self.peak_force=np.maximum(self.peak_force,np.abs(self.last_force))
        robot.control.joint_f.assign(self.last_force)

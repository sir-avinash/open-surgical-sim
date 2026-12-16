"""Experimental force-capped COM-frame attachment for Newton's CPU backend.

Uses equal/opposite body wrenches; never edits poses or joint coordinates.
Linear row limits use world axes; angular rows use the attachment frame.
Rows can join CoupledContactMotor or use the historical separate solve.
Full Bullet constraint/trajectory equivalence is not claimed.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .bounded_constraint import solve_bounded_rows


class BoundedWeld:
    supports_newton_contacts=False
    solver_requirement="BoundedWeld requires native MuJoCo CPU"
    def __init__(self,robot,parent,child,max_force=20.,erp=.2):
        if not self.supports_solver(robot):raise ValueError(self.solver_requirement)
        if parent==child:raise ValueError('Attachment bodies must differ')
        if not np.isfinite(max_force) or max_force<0:raise ValueError('Invalid force cap')
        if not np.isfinite(erp) or not 0<=erp<=1:raise ValueError('Invalid ERP')
        self.robot=robot;self.parent=parent;self.child=child
        self.max_force=max_force;self.erp=erp;self.active=True
        self.model=robot.solver.mj_model;self.data=robot.solver.mj_data
        mapping=robot.solver.mjc_body_to_newton.numpy()[0]
        self.native_parent=int(np.flatnonzero(mapping==parent)[0])
        self.native_child=int(np.flatnonzero(mapping==child)[0])
        self._synchronize()
        Rp=Rotation.from_matrix(self.data.xmat[self.native_parent].reshape(3,3))
        Rc=Rotation.from_matrix(self.data.xmat[self.native_child].reshape(3,3))
        self.offset=Rp.inv().apply(self.data.xipos[self.native_child]-self.data.xipos[self.native_parent])
        self.relative_rotation=Rp.inv()*Rc
        self.mass=np.zeros((self.model.nv,self.model.nv))
        self.last_force=np.zeros(6);self.peak_force=np.zeros(6)
        self.last_error=np.zeros(6);self.last_wrenches=np.zeros((2,6))
        self.last_anchors=np.zeros((2,3));self.last_coms=np.zeros((2,3))
        robot.force_controllers.append(self)

    def supports_solver(self,robot):return robot.solver.use_mujoco_cpu

    def _synchronize(self):
        r=self.robot
        r.solver._apply_mjc_control(r.model,r.state,r.control,self.data)
        r.solver._update_mjc_data(self.data,r.model,r.state)
        mujoco.mj_forward(self.model,self.data)

    def release(self):
        self.active=False
        if self in self.robot.force_controllers:self.robot.force_controllers.remove(self)
        self.last_force.fill(0.);self.last_wrenches.fill(0.)

    def constraint_rows(self,dt):
        """Build rows from synchronized native state, without solving or applying force."""
        m,d=self.model,self.data
        parent_com=d.xipos[self.native_parent].copy();child_com=d.xipos[self.native_child].copy()
        Rp=Rotation.from_matrix(d.xmat[self.native_parent].reshape(3,3))
        Rc=Rotation.from_matrix(d.xmat[self.native_child].reshape(3,3))
        anchor=parent_com+Rp.apply(self.offset)
        frame=Rp*self.relative_rotation
        basis=frame.as_matrix()
        # Bullet fixed rows use world translation axes and attachment-frame
        # angular axes; its angular stabilization uses XYZ Euler components.
        error=np.r_[child_com-anchor,(frame.inv()*Rc).as_euler('xyz')]
        Jp=np.zeros((3,m.nv));Jpr=np.zeros_like(Jp)
        Jc=np.zeros_like(Jp);Jcr=np.zeros_like(Jp)
        mujoco.mj_jac(m,d,Jp,Jpr,anchor,self.native_parent)
        mujoco.mj_jac(m,d,Jc,Jcr,child_com,self.native_child)
        J=np.vstack([Jc-Jp,basis.T@(Jcr-Jpr)])
        self.last_error=error
        self.last_anchors=np.array([anchor,child_com])
        self.last_coms=np.array([parent_com,child_com])
        self._row_basis=basis
        return J,-self.erp*error/dt

    def apply_row_force(self,force):
        """Apply the result for the most recently constructed rows exactly once."""
        force=np.asarray(force,dtype=float)
        if force.shape!=(6,) or not np.isfinite(force).all() or np.any(np.abs(force)>self.max_force+1e-10):
            raise ValueError('Invalid capped attachment force')
        F,T=force[:3],self._row_basis@force[3:]
        parent_wrench=np.r_[-F,-T-np.cross(self.last_anchors[0]-self.last_coms[0],F)]
        child_wrench=np.r_[F,T]
        forces=self.robot.state.body_f.numpy()
        forces[self.parent]+=parent_wrench;forces[self.child]+=child_wrench
        self.robot.state.body_f.assign(forces)
        self.last_force=force.copy()
        self.peak_force=np.maximum(self.peak_force,np.abs(force))
        self.last_wrenches=np.array([parent_wrench,child_wrench])

    def apply(self,dt):
        if not self.active:return
        self._synchronize()
        J,target=self.constraint_rows(dt)
        mujoco.mj_fullM(self.model,self.mass,self.data.qM)
        W=J@np.linalg.solve(self.mass,J.T)
        predicted_velocity=self.data.qvel+dt*self.data.qacc
        solution=solve_bounded_rows((W+W.T)*.5,J@predicted_velocity-target,dt,self.max_force,bullet_compatibility=True)
        self.apply_row_force(solution.force)

"""Experimental CPU integration of coupled motor/contact/friction impulses.

Uses Newton's mass matrix and contact geometry, then applies joint forces and
opposing body wrenches through Newton integration. Native contact response is
disabled to avoid double application. No pose or velocity is directly edited.
BoundedWeld attachments join the shared solve. Persistent manifolds, exact source
contact geometry and joint-limit coupling remain incomplete.
"""
import mujoco
import newton
import numpy as np
from .source_motor import SourceResponseMotor
from .motor_contact import solve_motor_contact_rows
from .bounded_weld import BoundedWeld
from .contact_geometry import offset_contact,bullet_tangent_basis


class CoupledContactMotor(SourceResponseMotor):
    # Fifty source iterations per 1/240 s tick, rather than fifty per substep.
    physics_substeps=1
    handles_force_controllers=True
    spinning_friction=False

    def __init__(self,robot,row_backend='warp',arm_force_limit=100000.):
        if row_backend not in ('numpy','warp'):raise ValueError('Unknown constraint row backend')
        super().__init__(robot,arm_force_limit=arm_force_limit)
        self.row_backend=row_backend
        self.row_solver=solve_motor_contact_rows
        if row_backend=='warp':
            from .warp_constraints import solve_motor_contact_rows_warp
            self.row_solver=solve_motor_contact_rows_warp
        self.contact_flag=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.model.opt.disableflags |= self.contact_flag
        self.body_map=robot.solver.mjc_body_to_newton.numpy()[0]
        self.last_contacts=[]
        self.last_spin_contacts=[]
        # Physical surface offsets are distinct from contact detection margins.
        self.surface_margins=np.zeros(self.model.ngeom)
        # Passive velocity-zero motors on joints the source never commands.
        self.hold_dofs=[]

    def hold_joint(self,label,force_limit):
        """Give one scene joint Bullet's default motor: zero velocity target, bounded row force.

        PyBullet's URDF importer motorizes every revolute and prismatic joint with a
        velocity motor (kp=0, kd=1, max impulse 1 per solver step). Joints the source
        never commands therefore resist motion up to that limit; the caller supplies
        the limit as a force at the controller's 1/240 s step (impulse 1 -> 240).
        """
        if not np.isfinite(force_limit) or force_limit<0:raise ValueError('Expected a nonnegative hold force limit')
        builder=self.robot.builder
        if label not in builder.joint_label:raise KeyError(label)
        index=list(builder.joint_label).index(label)
        if builder.joint_type[index] not in (newton.JointType.PRISMATIC,newton.JointType.REVOLUTE):
            raise ValueError(f'{label}: only single-axis joints have a default motor')
        if label.split('/')[-1] in self.robot.coordinates:raise ValueError(f'{label}: joint is already commanded')
        native=self.model.joint(label.replace('/','_')).id
        dof=int(self.model.jnt_dofadr[native])
        # Forces are written by MuJoCo dof and applied by Newton dof.
        if dof!=int(builder.joint_qd_start[index]):raise RuntimeError(f'{label}: MuJoCo and Newton dof order differ')
        self.hold_dofs.append((dof,float(force_limit)))

    def _forward_with_contacts(self):
        self.model.opt.disableflags &= ~self.contact_flag
        try:
            self.robot.solver._update_mjc_data(self.data,self.robot.model,self.robot.state)
            mujoco.mj_forward(self.model,self.data)
        finally:self.model.opt.disableflags |= self.contact_flag

    def after_step(self):
        # Expose contacts at the integrated state to task callbacks.
        self._forward_with_contacts()

    def _contact_points(self,index,position):
        """Force application points; the baseline uses a shared midpoint."""
        return position,position

    def apply(self,dt):
        r=self.robot;m=self.model;d=self.data
        if any(not isinstance(c,BoundedWeld) for c in r.force_controllers):
            raise TypeError('Coupled controller only supports BoundedWeld force controllers')
        if np.any(d.eq_active & (m.eq_type==1)):
            raise RuntimeError('Active native welds cannot join the coupled solve; use BoundedWeld')
        r.control.joint_f.zero_()
        r.solver._apply_mjc_control(r.model,r.state,r.control,d)
        self._forward_with_contacts()
        mujoco.mj_fullM(m,self.mass,d.qM)
        # mj_forward assembles all non-constraint forces, including applied
        # body wrenches. Contact/equality reactions are excluded from this term.
        free=d.qvel+dt*np.linalg.solve(self.mass,d.qfrc_smooth)
        J=[];targets=[];limits=[]
        alpha=1.-.9**(dt*240.)
        for q,_,nq,nd,limit in self.mapping:
            row=np.zeros(m.nv);row[nd]=1.;J.append(row)
            targets.append(alpha*(r.target[q]-d.qpos[nq])/dt);limits.append(limit)
        for nd,limit in self.hold_dofs:
            row=np.zeros(m.nv);row[nd]=1.;J.append(row);targets.append(0.);limits.append(limit)
        attachments=[]
        for attachment in tuple(r.force_controllers):
            if not attachment.active:continue
            rows,velocities=attachment.constraint_rows(dt)
            attachments.append((attachment,len(J)))
            J.extend(rows);targets.extend(velocities);limits.extend([attachment.max_force]*6)
        bounded_count=len(J)
        contacts=[];spin_candidates=[]
        for contact_index,contact in enumerate(d.contact):
            a,b=[int(m.geom_bodyid[int(g)]) for g in contact.geom]
            basis=np.asarray(contact.frame).reshape(3,3)
            position,distance=offset_contact(contact.pos,basis[0],contact.dist,
                                            *self.surface_margins[np.asarray(contact.geom,dtype=int)])
            point_a,point_b=self._contact_points(contact_index,position)
            A=np.zeros((3,m.nv));B=np.zeros_like(A)
            mujoco.mj_jac(m,d,A,None,point_a,a)
            mujoco.mj_jac(m,d,B,None,point_b,b)
            relative=B-A
            normal=basis[0]@relative
            if np.linalg.norm(normal)<1e-12:continue
            # The velocity-dependent block is commented out in Bullet 3.2.7.
            directions=np.vstack([basis[0],bullet_tangent_basis(basis[0])])
            index=len(J);J.append(normal)
            gap=distance+1e-5
            targets.append(-gap/dt if gap>0 else -.08*gap/dt)
            mu=min(10.,float(np.prod(m.geom_friction[np.asarray(contact.geom,dtype=int),0])))
            contacts.append((a,b,point_a,point_b,directions,relative,index,mu))
            if self.spinning_friction:
                material=m.geom_friction[np.asarray(contact.geom,dtype=int)]
                spin=min(10.,float(material[0,1]*material[1,0]+material[1,1]*material[0,0]))
                if spin>0:spin_candidates.append((a,b,point_a,point_b,directions[0],index,spin))
        normal_rows=[];coefficients=[];pairs=[]
        spin_rows=[]
        for a,b,pa,pb,direction,index,coefficient in spin_candidates:
            A=np.zeros((3,m.nv));B=np.zeros_like(A)
            mujoco.mj_jac(m,d,None,A,pa,a);mujoco.mj_jac(m,d,None,B,pb,b)
            row=direction@(B-A)
            if np.linalg.norm(row)<1e-12:continue
            spin_rows.append((a,b,direction,len(J)))
            J.append(row);targets.append(0.);normal_rows.append(index);coefficients.append(coefficient)
        for a,b,point_a,point_b,directions,relative,index,mu in contacts:
            first=len(J)
            for direction in directions[1:]:
                row=direction@relative
                if np.linalg.norm(row)<1e-12:continue
                J.append(row);targets.append(0.);normal_rows.append(index);coefficients.append(mu)
            if len(J)-first==2:pairs.append((first,first+1))
        if not J:
            self.last_force.fill(0.);self.last_contacts=[];self.last_spin_contacts=[]
            return
        J=np.array(J);W=J@np.linalg.solve(self.mass,J.T)
        solution=self.row_solver((W+W.T)/2,J@free-targets,dt,limits,
                                         friction_normals=normal_rows,friction_coefficients=coefficients,friction_pairs=pairs,
                                         spinning_count=len(spin_rows))
        self.last_force.fill(0.)
        for i,(_,nd,_,_,_) in enumerate(self.mapping):self.last_force[nd]=solution.force[i]
        for k,(nd,_) in enumerate(self.hold_dofs):self.last_force[nd]=solution.force[len(self.mapping)+k]
        self.peak_force=np.maximum(self.peak_force,np.abs(self.last_force))
        r.control.joint_f.assign(self.last_force)
        forces=r.state.body_f.numpy();cursor=bounded_count+len(contacts)+len(spin_rows);self.last_contacts=[]
        self.last_spin_contacts=[]
        for a,b,direction,index in spin_rows:
            torque=direction*solution.force[index]
            for body,sign in ((a,-1),(b,1)):
                mapped=int(self.body_map[body])
                if mapped>=0:forces[mapped,3:]+=sign*torque
            self.last_spin_contacts.append(dict(bodies=(a,b),torque=torque.copy()))
        for a,b,point_a,point_b,directions,relative,index,mu in contacts:
            force=directions[0]*solution.force[index]
            for direction in directions[1:]:
                if np.linalg.norm(direction@relative)<1e-12:continue
                force+=direction*solution.force[cursor];cursor+=1
            for body,point,sign in ((a,point_a,-1),(b,point_b,1)):
                mapped=int(self.body_map[body])
                if mapped<0:continue
                forces[mapped,:3]+=sign*force
                forces[mapped,3:]+=np.cross(point-d.xipos[body],sign*force)
            self.last_contacts.append(dict(bodies=(a,b),normal_force=float(solution.force[index]),force=force.copy(),
                                           points=(point_a.copy(),point_b.copy())))
        r.state.body_f.assign(forces)
        for attachment,start in attachments:
            attachment.apply_row_force(solution.force[start:start+6])

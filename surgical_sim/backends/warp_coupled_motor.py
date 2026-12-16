"""Experimental coupled row solve with Newton geometry and Warp integration.

CPU auxiliary kinematics and mass matrix; Warp row solve runs on CPU. Native
collision detection and native/Warp contact response stay disabled, avoiding
both planar compiler-shim contacts and duplicate response. Source parity is
not established for this profile.
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .coupled_motor import CoupledContactMotor
from .warp_response_motor import WarpResponseMotor
from .contact_geometry import bullet_tangent_basis


class WarpCoupledContactMotor(CoupledContactMotor,WarpResponseMotor):
    physics_substeps=1
    # This controller replaces the soft Warp contact response. Its ERP-based
    # rows use the source's 240 Hz step, not the soft-response time constant.
    contact_timestep_limit=1/240

    def __init__(self,robot):
        super().__init__(robot)
        robot.solver.mjw_model.opt.disableflags |= self.contact_flag
        self.peak_generated_contacts=0
        self.zero_normal_rows_seen=0

    def _forward_with_contacts(self):
        r=self.robot;s=r.solver;m=self.model;d=self.data
        m.opt.disableflags |= self.contact_flag
        s._update_mjc_data(d,r.model,r.state)
        mujoco.mj_forward(m,d)
        contacts=r.model.collide(r.state)
        count=int(contacts.rigid_contact_count.numpy()[0])
        capacity=min(contacts.rigid_contact_max,r.contact_profile.contact_capacity)
        if not 0<=count<=capacity:raise RuntimeError(f'Coupled Newton contact capacity exceeded: {count} > {capacity}')
        self.peak_generated_contacts=max(self.peak_generated_contacts,count)
        if not count:return
        shape0=contacts.rigid_contact_shape0.numpy()[:count]
        shape1=contacts.rigid_contact_shape1.numpy()[:count]
        bodies=r.model.shape_body.numpy();poses=r.state.body_q.numpy()
        def world_points(shapes,points):
            ids=bodies[shapes];out=points.copy();valid=ids>=0
            out[valid]=poses[ids[valid],:3]+Rotation.from_quat(poses[ids[valid],3:]).apply(points[valid])
            return out
        p0=contacts.rigid_contact_point0.numpy()[:count];p1=contacts.rigid_contact_point1.numpy()[:count]
        w0=world_points(shape0,p0);w1=world_points(shape1,p1)
        surface0=world_points(shape0,p0+contacts.rigid_contact_offset0.numpy()[:count])
        surface1=world_points(shape1,p1+contacts.rigid_contact_offset1.numpy()[:count])
        normals=contacts.rigid_contact_normal.numpy()[:count]
        lengths=np.linalg.norm(normals,axis=1)
        if not np.isfinite(lengths).all():raise ValueError('Nonfinite Newton contact normal')
        valid=lengths>1e-12
        # Degenerate convex contacts can have zero normals. They yield zero
        # normal Jacobian rows, which the coupled solver cannot constrain.
        # Count and omit them instead of inventing a contact direction.
        self.zero_normal_rows_seen=getattr(self,'zero_normal_rows_seen',0)+int(np.count_nonzero(~valid))
        normals[valid]/=lengths[valid,None]
        distances=np.einsum('ij,ij->i',w1-w0,normals)-contacts.rigid_contact_margin0.numpy()[:count]-contacts.rigid_contact_margin1.numpy()[:count]
        if s.newton_shape_to_mjc_geom is None:s._create_inverse_shape_mapping()
        geom=s.newton_shape_to_mjc_geom.numpy()
        for i in range(count):
            if not valid[i]:continue
            a,b=int(geom[shape0[i]]),int(geom[shape1[i]])
            if a<0 or b<0:continue
            contact=mujoco.MjContact()
            contact.geom[:]=[a,b]
            contact.pos[:]=(surface0[i]+surface1[i])*.5
            contact.dist=float(distances[i])
            contact.frame[:]=np.vstack([normals[i],bullet_tangent_basis(normals[i])]).ravel()
            contact.dim=3
            if mujoco.mj_addContact(m,d,contact):raise RuntimeError('Native auxiliary contact buffer overflow')

    def touching_bodies(self,query_bodies,target_bodies,*,max_distance=0.):
        """Query reported rows; None includes separated manifold candidates."""
        if max_distance is not None and (not np.isfinite(max_distance) or max_distance<0):raise ValueError('Invalid contact query distance')
        targets=set(target_bodies);queries=list(query_bodies);touch=[False]*len(queries)
        for contact in self.data.contact:
            if max_distance is not None and contact.dist>max_distance:continue
            a,b=[int(self.body_map[self.model.geom_bodyid[g]]) for g in contact.geom]
            for i,q in enumerate(queries):touch[i]|=(a==q and b in targets) or (b==q and a in targets)
        return touch

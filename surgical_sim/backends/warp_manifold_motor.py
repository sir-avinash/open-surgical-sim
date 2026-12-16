"""Experimental Newton contacts with source-style persistent witness geometry.

No Bullet runtime: source rules operate on Newton-generated witnesses. Contact
generation/order, warm starts, rolling friction and full task parity remain
unverified. Box-box pairs retain sharp outer dimensions as in Bullet's detector.
Source multibody spinning friction is an optional experimental row path.
"""
import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation
from .contact_geometry import bullet_tangent_basis
from .contact_manifold import ContactManifold
from .warp_coupled_motor import WarpCoupledContactMotor


class WarpManifoldMotor(WarpCoupledContactMotor):
    force_mode='fresh'
    witness_force_points=False
    def __init__(self,robot):
        if self.force_mode not in ('fresh','persistent','hybrid'):raise ValueError('Unknown contact force mode')
        self.manifolds={};self.manifold_bodies={};self.manifold_box_pairs={};self._last_poses=None
        self.peak_manifold_contacts=0
        self.force_points=[]
        super().__init__(robot)
        self.thresholds=robot.builder.source_contact_thresholds

    def _records(self):
        if not self.data.ncon:return []
        inverse={int(g):i for i,g in enumerate(self.robot.solver.newton_shape_to_mjc_geom.numpy()) if g>=0}
        types=self.robot.model.shape_type.numpy();bodies=self.robot.model.shape_body.numpy();records=[]
        for c in self.data.contact:
            g=tuple(int(x) for x in c.geom);shapes=[inverse[x] for x in g]
            n=np.asarray(c.frame[:3]).copy();position=np.asarray(c.pos).copy();distance=float(c.dist)
            n/=np.linalg.norm(n)
            body=tuple(int(bodies[x]) for x in shapes)
            if g[0]>g[1]:g=g[::-1];body=body[::-1];n=-n
            records.append((g,body,position,n,distance,all(types[x]==newton.GeoType.BOX for x in shapes)))
        return records

    def _generated_records(self):
        super()._forward_with_contacts();records=self._records()
        model=self.robot.model;types=model.shape_type.numpy();margins=model.shape_margin.numpy().copy();scales=model.shape_scale.numpy().copy()
        rounded=(types==newton.GeoType.BOX)&(margins>0)
        if not rounded.any():return [row for row in records if not row[-1] or row[4]<=0.]
        # CPU Warp numpy views alias device buffers: restoration needs owned copies.
        sharp_scales=scales.copy();sharp_scales[rounded]+=margins[rounded,None]
        sharp_margins=margins.copy();sharp_margins[rounded]=0.
        try:
            model.shape_scale.assign(sharp_scales);model.shape_margin.assign(sharp_margins)
            super()._forward_with_contacts();sharp=[row for row in self._records() if row[-1] and row[4]<=0.]
        finally:model.shape_scale.assign(scales);model.shape_margin.assign(margins)
        return [row for row in records if not row[-1]]+sharp

    def _forward_with_contacts(self):
        records=self._generated_records();poses=self.robot.state.body_q.numpy().astype(float)
        if self._last_poses is None or not np.array_equal(poses,self._last_poses):
            normalized=poses.copy();normalized[:,3:]/=np.linalg.norm(normalized[:,3:],axis=1)[:,None]
            rotations=Rotation.from_quat(normalized[:,3:])
            for key,bodies,position,normal,distance,is_box in records:
                if any(body not in self.thresholds for body in bodies):raise ValueError('Missing source body contact threshold')
                threshold=min(self.thresholds[body] for body in bodies)
                if key not in self.manifolds:
                    self.manifolds[key]=ContactManifold(threshold);self.manifold_bodies[key]=bodies
                    self.manifold_box_pairs[key]=is_box
                # Newton normals point A->B; source witnesses use normal on B.
                world_a=position-normal*distance*.5;world_b=position+normal*distance*.5
                a,b=bodies
                local_a=rotations[a].inv().apply(world_a-poses[a,:3])
                local_b=rotations[b].inv().apply(world_b-poses[b,:3])
                self.manifolds[key].add(local_a,local_b,-normal,distance)
            for key,manifold in list(self.manifolds.items()):
                a,b=self.manifold_bodies[key];manifold.refresh(normalized[a],normalized[b])
                if not manifold.points:del self.manifolds[key];del self.manifold_bodies[key];del self.manifold_box_pairs[key]
            self._last_poses=poses.copy()
        # Task queries always use owned witnesses. Applying cached witnesses to
        # force rows is a separate opt-in experiment, not implied by persistence.
        self.data.ncon=0
        total=sum(len(m.points) for m in self.manifolds.values())
        if total>self.robot.contact_profile.contact_capacity:raise RuntimeError('Persistent contact capacity exceeded')
        self.peak_manifold_contacts=max(self.peak_manifold_contacts,total)
        force_rows=[]
        if self.force_mode!='fresh':
            force_rows.extend((key,(p.world_a+p.world_b)*.5,-p.normal_on_b,p.distance,p.world_a,p.world_b)
                for key,m in self.manifolds.items() if self.force_mode=='persistent' or not self.manifold_box_pairs[key] for p in m.points)
        if self.force_mode!='persistent':
            force_rows.extend((key,position,normal,distance,position-normal*distance*.5,position+normal*distance*.5)
                for key,_,position,normal,distance,is_box in records
                if self.force_mode=='fresh' or is_box)
        if len(force_rows)>self.robot.contact_profile.contact_capacity:raise RuntimeError('Contact force-row capacity exceeded')
        self.force_points=[]
        for key,position,normal,distance,point_a,point_b in force_rows:
            contact=mujoco.MjContact();contact.geom[:]=key;contact.pos[:]=position;contact.dist=distance
            contact.frame[:]=np.vstack([normal,bullet_tangent_basis(normal)]).ravel();contact.dim=3
            if mujoco.mj_addContact(self.model,self.data,contact):raise RuntimeError('Auxiliary contact buffer overflow')
            self.force_points.append((point_a.copy(),point_b.copy()))

    def _contact_points(self,index,position):
        if not self.witness_force_points:return super()._contact_points(index,position)
        # Bullet builds each body's Jacobian and friction torque at its own
        # witness, including tangential drift retained by the manifold.
        return self.force_points[index]

    def persistent_contacts(self,query_bodies,target_bodies):
        targets=set(target_bodies);queries=list(query_bodies);result=[False]*len(queries)
        for key,manifold in self.manifolds.items():
            if not manifold.points:continue
            a,b=self.manifold_bodies[key]
            for i,q in enumerate(queries):result[i]|=(a==q and b in targets) or (b==q and a in targets)
        return result

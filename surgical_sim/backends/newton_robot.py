"""SurRoL URDF articulations running in Newton; no Bullet runtime.

Source inertia tensors use Bullet's collision-AABB approximation. Actuator
and contact solver parity are not yet established.
"""
import numpy as np
import newton
import warp as wp
from surgical_sim.assets import asset_path
from .urdf_assets import prepared_urdf,restore_collision_inertias,apply_contact_materials
from .source_inertia import apply_source_inertias
from .visual_materials import apply_primitive_materials

class NewtonRobot:
    def __init__(self, kind='psm', source='main', device='cpu', scale=1.0, base_transform=None, scene_builder=None,
                 secondary_base_transform=None, robot_urdf=None, contact_profile=None,compiler_zero_boxes=False,
                 ecm_base_transform=None):
        if kind not in ('psm', 'ecm'):
            raise ValueError(kind)
        if secondary_base_transform is not None and kind!='psm':
            raise ValueError('A second arm is supported only for PSM')
        if ecm_base_transform is not None and kind!='psm':
            raise ValueError('An auxiliary ECM requires a primary PSM')
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()
        robot_path=asset_path(robot_urdf or f'{kind}/{kind}.urdf',source)
        self.robot_urdf=robot_path
        self.contact_profile=contact_profile
        self.contact_diagnostics={"peak_contacts":0,"peak_constraints":0}
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        b.add_urdf(str(prepared_urdf(robot_path)), floating=False,
                   xform=base_transform, scale=scale, enable_self_collisions=False, collapse_fixed_joints=False)
        apply_contact_materials(b,robot_path)
        apply_primitive_materials(b,robot_path)
        apply_source_inertias(b,robot_path,scale=scale)
        self.arm_prefixes=[kind]
        if secondary_base_transform is not None:
            first_body=b.body_count;first_joint=b.joint_count
            path=robot_path
            b.add_urdf(str(prepared_urdf(path)),floating=False,xform=secondary_base_transform,
                       scale=scale,enable_self_collisions=False,collapse_fixed_joints=False)
            apply_contact_materials(b,path,first_body=first_body)
            apply_primitive_materials(b,path,first_body=first_body)
            apply_source_inertias(b,path,scale=scale,first_body=first_body)
            for i in range(first_body,b.body_count):
                b.body_label[i]='psm2/'+b.body_label[i].split('/')[-1].replace('psm_','psm2_',1)
            for i in range(first_joint,b.joint_count):
                b.joint_label[i]='psm2/'+b.joint_label[i].split('/')[-1].replace('psm_','psm2_',1)
            self.arm_prefixes.append('psm2')
        if ecm_base_transform is not None:
            first_body=b.body_count
            path=asset_path('ecm/ecm.urdf',source)
            b.add_urdf(str(prepared_urdf(path)),floating=False,xform=ecm_base_transform,
                       scale=scale,enable_self_collisions=False,collapse_fixed_joints=False)
            apply_contact_materials(b,path,first_body=first_body)
            apply_primitive_materials(b,path,first_body=first_body)
            apply_source_inertias(b,path,scale=scale,first_body=first_body)
            self.arm_prefixes.append('ecm')
        self.builder = b
        self.kind = kind
        self.scale = scale
        self.joints = {name.split('/')[-1]: i for i, name in enumerate(b.joint_label)}
        self.bodies = {name.split('/')[-1]: i for i, name in enumerate(b.body_label)}
        self.coordinates = {name: b.joint_q_start[i] for name,i in self.joints.items()
                            if b.joint_type[i] != newton.JointType.FIXED}
        self.native_joint_names={name:b.joint_label[self.joints[name]].replace('/','_') for name in self.coordinates}
        # Newton imports the URDF mimic graph. Adding the same follower
        # relationships again duplicates equality rows in the native solver.
        # Explicit actuator gains are a port parameter, not upstream force parity.
        for i,t in enumerate(b.joint_type):
            if t != newton.JointType.FIXED:
                d = b.joint_qd_start[i]
                b.joint_target_ke[d] = 40000.0 if t == newton.JointType.PRISMATIC else 4000.0
                b.joint_target_kd[d] = 400.0 if t == newton.JointType.PRISMATIC else 40.0
        if scene_builder is not None:
            scene_builder(b)
        self.fixed_contact_filter=contact_profile.apply(b) if contact_profile is not None else None
        self.geometry_inertia_bodies=restore_collision_inertias(b)
        self.model = b.finalize(device=device)
        self.model.surrol_shape_opacity=dict(getattr(b,'surrol_shape_opacity',{}))
        self.model.surrol_shape_texture_overrides=dict(getattr(b,'surrol_shape_texture_overrides',{}))
        self.model.surrol_shape_uv_defaults=dict(getattr(b,'surrol_shape_uv_defaults',{}))
        self.state = self.model.state()
        self.next_state = self.model.state()
        self.control = self.model.control()
        contact_options={'use_mujoco_cpu':device=='cpu'} if contact_profile is None else contact_profile.solver_options()
        solver_options={**contact_options,'solver':'Newton','integrator':'implicitfast','enable_multiccd':True}
        self.compiler_zero_box_shapes=[]
        if compiler_zero_boxes:
            from .compiler_geometry import solver_with_zero_box_proxies
            self.solver,self.compiler_zero_box_shapes=solver_with_zero_box_proxies(self.model,**solver_options)
        else:self.solver=newton.solvers.SolverMuJoCo(self.model,**solver_options)
        newton.eval_fk(self.model,self.model.joint_q,self.model.joint_qd,self.state)
        self.target = self.model.joint_q.numpy().copy()
        self._sync_control()
        self.motor_controller=None
        self.force_controllers=[]

    def command(self, positions, *, check_limits=True):
        """Set motor targets atomically; physical joint limits remain in force.

        Source-compatible wrappers may validate their own target ranges and
        disable this URDF target check. Nonfinite values are always rejected.
        """
        proposed=self.target.copy()
        for name,value in positions.items():
            if name not in self.coordinates:
                raise KeyError(name)
            i=self.coordinates[name]
            j=self.joints[name]; d=self.builder.joint_qd_start[j]
            lo,hi=self.builder.joint_limit_lower[d],self.builder.joint_limit_upper[d]
            if not np.isfinite(value) or (check_limits and (value < lo or value > hi)):
                raise ValueError(f'{name}: {value} outside [{lo}, {hi}]')
            proposed[i]=value
        self.target=proposed
        for prefix in self.arm_prefixes:
            pitch=self.target[self.coordinates[f'{prefix}_pitch_end_joint']]
            for name,coef in [('back',1),('bottom',-1),('top',-1),('front',1)]:
                self.target[self.coordinates[f'{prefix}_pitch_{name}_joint']]=coef*pitch
            if prefix.startswith('psm'):
                self.target[self.coordinates[f'{prefix}_tool_gripper2_joint']]=-self.target[self.coordinates[f'{prefix}_tool_gripper1_joint']]
        self._sync_control()

    def _sync_control(self):
        # Joint positions have 7 values for a free root; controls use velocity
        # coordinates (6). Only scalar robot motors get position targets.
        controls=self.control.joint_target_pos.numpy()
        for name,q in self.coordinates.items():
            d=self.builder.joint_qd_start[self.joints[name]]
            controls[d]=self.target[q]
        self.control.joint_target_pos.assign(controls)

    def reset_joint(self,positions):
        """Explicit episode reset; never used to advance normal simulation."""
        self.command(positions)
        self.model.joint_q.assign(self.target)
        self.model.joint_qd.zero_()
        # eval_fk only updates body poses/twists. MuJoCo reads joint coordinates
        # from State, so both buffers must also receive the reset coordinates.
        for state in (self.state,self.next_state):
            state.joint_q.assign(self.model.joint_q)
            state.joint_qd.zero_()
            newton.eval_fk(self.model,state.joint_q,state.joint_qd,state)

    def reset_arm_joints(self,prefix,positions):
        """Reset one robot to a pose without resetting other robots or free objects.

        Unspecified joints retain their measured positions, matching source
        Arm.reset_joint's redundant-joint handling. All selected velocities
        are cleared; normal simulation must use command() instead.
        """
        if prefix not in self.arm_prefixes:raise ValueError(f'Unknown arm: {prefix}')
        selected={name:i for name,i in self.coordinates.items() if name.startswith(prefix+'_')}
        if any(name not in selected for name in positions):
            raise ValueError('Reset positions must belong to the selected arm')
        q=self.state.joint_q.numpy();qd=self.state.joint_qd.numpy()
        values={name:float(q[i]) for name,i in selected.items()}
        values.update(positions)
        self.command(values)
        for name,i in selected.items():
            q[i]=self.target[i]
            qd[self.builder.joint_qd_start[self.joints[name]]]=0.
        for state in (self.state,self.next_state):
            state.joint_q.assign(q);state.joint_qd.assign(qd)
            newton.eval_fk(self.model,state.joint_q,state.joint_qd,state)

    def step(self, dt=1/240, substeps=None):
        if substeps is None:substeps=getattr(self.motor_controller,'physics_substeps',4)
        profile=getattr(self,'contact_profile',None)
        if profile is not None:
            limit=getattr(self.motor_controller,'contact_timestep_limit',profile.response_time/2)
            if limit<=0 or not np.isfinite(limit) or substeps<1 or dt<=0 or not np.isfinite(dt) or dt/substeps>limit:
                raise ValueError('Contact profile requires positive substeps within its controller timestep limit')
            if any(not getattr(controller,'supports_newton_contacts',False) for controller in self.force_controllers):
                raise NotImplementedError('Force controller does not support the Newton contact path')
        for _ in range(substeps):
            self.state.clear_forces()
            if self.motor_controller is not None:self.motor_controller.apply(dt/substeps)
            if not getattr(self.motor_controller,'handles_force_controllers',False):
                for controller in tuple(self.force_controllers):controller.apply(dt/substeps)
            # SolverMuJoCo performs native collision detection on CPU; running
            # Newton narrow phase as well computes contacts that CPU step ignores.
            contacts = None if self.solver.use_mujoco_cpu else self.model.collide(self.state)
            if profile is not None:
                count=int(contacts.rigid_contact_count.numpy()[0])
                self.contact_diagnostics['peak_contacts']=max(count,self.contact_diagnostics['peak_contacts'])
                capacity=min(int(contacts.rigid_contact_max),int(self.solver.mjw_data.naconmax))
                if count>capacity:raise RuntimeError(f'Newton contact capacity exceeded: {count} > {capacity}')
            self.solver.step(self.state,self.next_state,self.control,contacts,dt/substeps)
            if profile is not None:
                count=int(self.solver.mjw_data.nefc.numpy().max())
                self.contact_diagnostics['peak_constraints']=max(count,self.contact_diagnostics['peak_constraints'])
                if count>int(self.solver.mjw_data.njmax):raise RuntimeError('Newton constraint capacity exceeded')
            self.state,self.next_state=self.next_state,self.state
        if self.motor_controller is not None and hasattr(self.motor_controller,'after_step'):
            self.motor_controller.after_step()

    def measured_joints(self):
        q=self.state.joint_q.numpy()
        return {name:float(q[i]) for name,i in self.coordinates.items()}

    def reset_free_body_pose(self,body,position,orientation):
        """Explicit reset-only placement of a world-root free body; preserve other state."""
        pose=np.r_[position,orientation].astype(float)
        if pose.shape!=(7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]),1.):
            raise ValueError('Expected a finite position and unit quaternion')
        joints=[j for j,child in enumerate(self.builder.joint_child) if child==body and
                self.builder.joint_type[j]==newton.JointType.FREE and self.builder.joint_parent[j]==-1]
        if len(joints)!=1:raise ValueError('Body must have one world-root free joint')
        joint=joints[0];qstart=self.builder.joint_q_start[joint];dstart=self.builder.joint_qd_start[joint]
        q=self.state.joint_q.numpy();qd=self.state.joint_qd.numpy()
        q[qstart:qstart+7]=pose;qd[dstart:dstart+6]=0.
        self.target[qstart:qstart+7]=pose
        self.model.joint_q.assign(q);self.model.joint_qd.assign(qd)
        for state in (self.state,self.next_state):
            state.joint_q.assign(q);state.joint_qd.assign(qd)
            newton.eval_fk(self.model,state.joint_q,state.joint_qd,state)

    def link_pose(self,name):
        return self.state.body_q.numpy()[self.bodies[name]].copy()

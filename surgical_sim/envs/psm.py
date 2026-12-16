"""Shared SurRoL single-PSM needle scene with a Newton rigid-body backend.

Source: SurRoL main a903fa6, MIT. See licenses/surrol-MIT.txt.
Uses the old four-value Gym API; optional Gymnasium adaptation is separate.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import newton
from surgical_sim.assets import asset_path
from surgical_sim.backends.urdf_assets import prepared_urdf,apply_contact_materials,root_inertial_frame
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.visual_materials import apply_primitive_materials
from surgical_sim.backends.source_inertia import apply_source_inertias
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.tasks.contracts import psm_action_target,needle_reach_oracle,success,sparse_reward

class PsmEnv:
    ASSET_SOURCE='main'
    CONTACT_PROFILE=None
    ROBOT_URDF='psm/psm.urdf'
    RESET_SETTLE_STEPS=60
    OBJECT_URDF="needle/needle_40mm.urdf"
    TRAY_URDF="tray/tray_pad.urdf"
    TRAY_POSITION=(.55,0,.6751)
    TRAY_COLOR=None
    TRAY_FLOATING=False
    WAYPOINT_BODY="waypoint_1"
    has_object=False
    block_gripper=True
    lock_yaw=True
    SCALING=5.
    # Source PsmEnv.WORKSPACE_LIMITS1; task scenes with their own limits override it.
    WORKSPACE_LIMITS1=((.50,.60),(-.05,.05),(.675,.745))
    ACTION_SIZE=5
    max_episode_steps=50
    active=['psm_'+n+'_joint' for n in ['yaw','pitch_end','main_insertion','tool_roll','tool_pitch','tool_yaw']]

    def __init__(self,seed=None,controller_factory=None):
        self.controller_factory=controller_factory
        from gymnasium import spaces
        self.action_space=spaces.Box(-1.,1.,shape=(5,),dtype=np.float32)
        self.observation_space=spaces.Dict({
            "observation":spaces.Box(-np.inf,np.inf,shape=(19 if self.has_object else 7,),dtype=np.float64),
            "achieved_goal":spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64),
            "desired_goal":spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64)})
        self.rng=np.random.RandomState(seed)
        # Original NeedleReach.WORKSPACE_LIMITS is unused by PsmEnv: preserve
        # PsmEnv.WORKSPACE_LIMITS1 and its EEF collision-margin offset exactly.
        self.workspace_limits1=(np.array(self.WORKSPACE_LIMITS1)+np.array([0,0,.0102])[:,None])*self.SCALING
        self.base=np.eye(4)
        self.base[:3,:3]=Rotation.from_euler('z',np.deg2rad(-110)).as_matrix()
        self.base[:3,3]=np.array([.05,.24,.8524])*self.SCALING
        self.kinematics=UrdfKinematics(asset_path(self.ROBOT_URDF,self.ASSET_SOURCE),scale=self.SCALING,base_pose=self.base)
        self.robot=None
        self.reset()

    def _add_asset(self,b,path,position,rotation=(0,0,0,1),floating=False,scale=None):
        scale=self.SCALING if scale is None else float(scale)
        if not np.isfinite(scale) or scale<=0:raise ValueError('Expected positive finite asset scale')
        start=b.body_count
        if floating:
            C=root_inertial_frame(asset_path(path,self.ASSET_SOURCE));C[:3,3]*=scale
            R=Rotation.from_quat(rotation)
            position=np.asarray(position)+R.apply(C[:3,3])
            rotation=(R*Rotation.from_matrix(C[:3,:3])).as_quat()
        b.add_urdf(str(prepared_urdf(asset_path(path,self.ASSET_SOURCE),rebase_root=floating)),xform=wp.transform(position,rotation),scale=scale,
                   floating=floating,enable_self_collisions=False,collapse_fixed_joints=False)
        apply_contact_materials(b,asset_path(path,self.ASSET_SOURCE),first_body=start)
        apply_primitive_materials(b,asset_path(path,self.ASSET_SOURCE),first_body=start)
        apply_source_inertias(b,asset_path(path,self.ASSET_SOURCE),scale=scale,first_body=start,rebase_root=floating)
        return {n.split('/')[-1]:i for i,n in enumerate(b.body_label) if i>=start}

    def _scene(self,b):
        def add(*args,**kwargs):return self._add_asset(b,*args,**kwargs)
        self.table_bodies=add('table/table.urdf',np.array([.5,0,.001])*self.SCALING)
        tray_shapes=b.shape_count
        self.tray_bodies=add(self.TRAY_URDF,np.array(self.TRAY_POSITION)*self.SCALING,floating=self.TRAY_FLOATING)
        if self.TRAY_COLOR is not None:
            for i in range(tray_shapes,b.shape_count):
                if b.shape_flags[i]&newton.ShapeFlags.VISIBLE:b.shape_color[i]=wp.vec3(self.TRAY_COLOR)
        p,rotation=self._sample_object_pose()
        self.needle_spawn=p.copy()
        self.needle_bodies=add(self.OBJECT_URDF,p,rotation,True)
        self._configure_scene(b)
        self._add_ground(b)

    def _add_ground(self,b):
        b.add_ground_plane()

    def _sample_object_pose(self):
        w=self.workspace_limits1
        yaw=(self.rng.rand()-.5)*np.pi
        p=np.array([w[0].mean()+(self.rng.rand()-.5)*.1,w[1].mean()+(self.rng.rand()-.5)*.1,w[2,0]+.01])
        return p,Rotation.from_euler('z',yaw).as_quat()

    def _make_robot(self):
        return NewtonRobot('psm',source=self.ASSET_SOURCE,robot_urdf=self.ROBOT_URDF,scale=self.SCALING,contact_profile=self.CONTACT_PROFILE,
            base_transform=wp.transform(self.base[:3,3],Rotation.from_matrix(self.base[:3,:3]).as_quat()),scene_builder=self._scene)

    def reset(self,seed=None):
        if seed is not None:self.rng=np.random.RandomState(seed)
        self.robot=self._make_robot()
        pose=np.eye(4)
        w=self.workspace_limits1
        pose[:3,3]=self._initial_position()
        pose[:3,:3]=Rotation.from_quat([.5,.5,-.5,-.5]).as_matrix()
        result=self.kinematics.inverse('psm_tool_yaw_link',pose,self.active,[0,0,.5,0,0,0])
        if not result['success']:raise RuntimeError(f'Initial IK failed: {result}')
        self.robot.reset_joint(result['positions'])
        if self.controller_factory is not None:self.controller_factory(self.robot)
        initial=self.kinematics.forward({n:0. for n in self.active})['psm_tool_yaw_link']
        self.locked_angles=np.array([-np.pi/2,0,Rotation.from_matrix(initial[:3,:3]).as_euler('xyz')[2]])
        for _ in range(self.RESET_SETTLE_STEPS):self.robot.step()
        self.goal=self._sample_goal()
        self._sample_goal_callback()
        self.elapsed_steps=0
        return self._get_obs()

    def _get_obs(self):
        eef=self.robot.link_pose('psm_tool_yaw_link')
        q=self.robot.measured_joints()
        state=np.r_[eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),-q['psm_tool_gripper1_joint']+q['psm_tool_gripper2_joint']]
        achieved=self.robot.link_pose('psm_tool_tip_link')[:3].astype(np.float64)
        if self.has_object:
            body=self.robot.state.body_q.numpy()[self.needle_bodies['baseLink']]
            object_pos=body[:3]+Rotation.from_quat(body[3:]).apply(self.robot.model.body_com.numpy()[self.needle_bodies['baseLink']])
            waypoint=self._waypoint_pose()
            state=np.r_[state,object_pos,object_pos-state[:3],waypoint[:3],Rotation.from_quat(waypoint[3:]).as_euler('xyz')]
            achieved=waypoint[:3].astype(np.float64)
        return {'observation':state,'achieved_goal':achieved, 'desired_goal':self.goal.copy()}

    def _set_action(self,action):
        """Dispatch a Cartesian command without advancing physical or episode time."""
        a=np.asarray(action,dtype=float).copy()
        if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected a finite five-dimensional action')
        if self.lock_yaw:a[3]=0
        eef=self.robot.link_pose('psm_tool_yaw_link')
        p,r,jaw=self._action_target(eef,a)
        target=np.eye(4);target[:3,3]=p;target[:3,:3]=Rotation.from_euler('xyz',r).as_matrix()
        measured=self.robot.measured_joints()
        ik=self.kinematics.inverse('psm_tool_yaw_link',target,self.active,[measured[n] for n in self.active])
        if not ik['success']:raise RuntimeError(f'Action IK failed: {ik}')
        self.robot.command({**ik['positions'],'psm_tool_gripper1_joint':-jaw/2})
        self._before_step(a)
        return ik

    def _action_target(self,eef,action):
        return psm_action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),action,
            self.workspace_limits1,self.locked_angles,scale=self.SCALING,block_gripper=self.block_gripper)

    def step(self,action):
        ik=self._set_action(action)
        for _ in range(48):self.robot.step() # Source action duration 0.2 seconds.
        self._step_callback()
        self.elapsed_steps+=1
        obs=self._get_obs()
        info={'is_success':self._is_success(obs['achieved_goal'],self.goal),
              'backend':'newton','TimeLimit.truncated':self.elapsed_steps>=self.max_episode_steps,
              'ik_position_error':ik['position_error']}
        return obs,self.compute_reward(obs['achieved_goal'],self.goal,info),self.elapsed_steps>=self.max_episode_steps,info

    def _initial_position(self):
        w=self.workspace_limits1
        return [w[0,0],w[1,1],w[2,1]]

    def _waypoint_pose(self):
        return self.robot.state.body_q.numpy()[self.needle_bodies[self.WAYPOINT_BODY]].copy()

    def _sample_goal(self):
        return self._waypoint_pose()[:3]+[0,0,.005*self.SCALING]

    def _configure_scene(self,b):pass
    def _sample_goal_callback(self):pass
    def _before_step(self,action):pass
    def _step_callback(self):pass

    def _is_success(self,achieved,desired):return success(achieved,desired,scale=self.SCALING)
    def compute_reward(self,achieved,desired,info=None):return sparse_reward(achieved,desired,scale=self.SCALING)
    def get_oracle_action(self,obs):return needle_reach_oracle(obs)
    def close(self):self.robot=None

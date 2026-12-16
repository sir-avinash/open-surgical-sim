"""Shared SurRoL ECM runtime on Newton, retaining source RCM observations.

Ported from SurRoL main a903fa6 (MIT). RGB rendering and visual goal marker
are not implemented here. Newton actuator dynamics are not Bullet parity.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.robots.kinematics import UrdfKinematics


class EcmEnv:
    ASSET_SOURCE = 'main'
    RESET_SETTLE_STEPS = 60
    SCALING = 1.
    ACTION_SIZE = 3
    OBSERVATION_SIZE = 6
    GOAL_SIZE = 3
    DISTANCE_THRESHOLD = .005
    WORKSPACE_LIMITS = ((.45,.55),(-.05,.05),(.60,.70))
    max_episode_steps = 50
    active = ['ecm_'+name+'_joint' for name in ('yaw', 'pitch_end', 'main_insertion', 'tool')]

    def __init__(self, seed=None, controller_factory=None):
        from gymnasium import spaces
        self.controller_factory = controller_factory
        self.rng = np.random.RandomState(seed)
        self.workspace_limits = np.array(self.WORKSPACE_LIMITS)
        self.action_space = spaces.Box(-1.,1.,shape=(self.ACTION_SIZE,),dtype=np.float32)
        self.observation_space = spaces.Dict({name: spaces.Box(-np.inf,np.inf,shape=(size,),dtype=np.float64)
            for name,size in [('observation',self.OBSERVATION_SIZE),('achieved_goal',self.GOAL_SIZE),('desired_goal',self.GOAL_SIZE)]})
        self.base = np.eye(4)
        self.base[:3,3] = [-.05,0,1.0024]
        self.base[:3,:3] = Rotation.from_euler('y',np.pi/6).as_matrix()
        self.kinematics = UrdfKinematics(asset_path('ecm/ecm.urdf',self.ASSET_SOURCE),base_pose=self.base)
        self.rcm = self.kinematics.forward({})['ecm_remote_center_link']
        self.tool_T_tip = np.eye(4)
        self.tool_T_tip[:3,:3] = [[0,1,0],[-1,0,0],[0,0,1]]
        self.robot=None
        self.reset()

    def reset(self, seed=None):
        if seed is not None:self.rng = np.random.RandomState(seed)
        self.robot = NewtonRobot('ecm',source=self.ASSET_SOURCE,base_transform=wp.transform(self.base[:3,3],
            Rotation.from_matrix(self.base[:3,:3]).as_quat()),scene_builder=self._scene)
        from surgical_sim.robots.ecm_control import CameraVelocityController
        initial=self.kinematics.forward({})
        self.camera_controller=CameraVelocityController(initial['ecm_end_link'],initial['ecm_tip_link'])
        self._setup_robot()
        if self.controller_factory is not None:self.controller_factory(self.robot)
        for _ in range(self.RESET_SETTLE_STEPS):self.robot.step()
        self.goal = self._sample_goal()
        self.elapsed_steps = 0
        return self._get_obs()

    def _get_obs(self):
        pose = self.robot.link_pose('ecm_tool_link')
        world = np.eye(4);world[:3,3] = pose[:3]
        world[:3,:3] = Rotation.from_quat(pose[3:]).as_matrix()
        local = np.linalg.inv(self.rcm)@world@self.tool_T_tip
        return {'observation':np.r_[local[:3,3],Rotation.from_matrix(local[:3,:3]).as_euler('xyz')],
            'achieved_goal':self.robot.link_pose('ecm_end_link')[:3].astype(float),
            'desired_goal':self.goal.copy()}

    def _scene(self, builder):self._add_ground(builder)
    def _add_ground(self, builder):builder.add_ground_plane(height=-.001)

    def _setup_robot(self):raise NotImplementedError
    def _sample_goal(self):raise NotImplementedError
    def get_oracle_action(self, obs):raise NotImplementedError

    def _is_success(self, achieved, desired):
        return (np.linalg.norm(np.asarray(achieved)-desired,axis=-1)<self.DISTANCE_THRESHOLD).astype(np.float32)

    def compute_reward(self, achieved, desired, info=None):
        return self._is_success(achieved,desired)-1.

    def _command_source_joints(self, values):
        values=np.asarray(values,float)
        if values.shape!=(4,) or not np.isfinite(values).all():raise ValueError('Expected four finite coordinates')
        lower=[-np.pi/2,np.deg2rad(-45),-.01,-np.inf]
        upper=[np.pi/2,np.deg2rad(66.4),.254,np.inf]
        accepted=bool(np.all((values>=lower)&(values<=upper)))
        if accepted:self.robot.command(dict(zip(self.active,values)),check_limits=False)
        return {'command_accepted':accepted}

    def _camera_velocity_action(self, action):
        measured=self.robot.measured_joints()
        q=np.array([measured[n] for n in self.active])
        rotation=Rotation.from_quat(self.robot.link_pose('ecm_tip_link')[3:]).as_matrix()
        dq=self.camera_controller.velocity_to_joints(np.asarray(action)*.01,q,rotation)
        return self._command_source_joints(q+.05*dq)

    def _apply_action(self, action):raise NotImplementedError

    def step(self, action):
        action = np.asarray(action,float)
        if action.shape == (self.ACTION_SIZE,1):action = action[:,0]
        if action.shape != (self.ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError(f'Expected a finite {self.ACTION_SIZE}-dimensional action')
        details = self._apply_action(np.clip(action,-1,1))
        for _ in range(24):self.robot.step()
        self.elapsed_steps += 1
        obs = self._get_obs()
        done = self.elapsed_steps >= self.max_episode_steps
        info = {'is_success':self._is_success(obs['achieved_goal'],self.goal),'backend':'newton',
            'TimeLimit.truncated':done, **details}
        return obs,self.compute_reward(obs['achieved_goal'],self.goal),done,info

    def camera_matrices(self, width=256, height=256):
        from surgical_sim.robots.ecm_camera import camera_matrices
        return camera_matrices(self.robot.link_pose('ecm_end_link'),
            self.robot.link_pose('ecm_tip_link')[:3],width,height)

    def close(self):self.robot = None

"""Distinct Dev psm_env_RL reset, action and recording contract."""
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.tasks.contracts import dev_rl_psm_action_target
from surgical_sim.assets import asset_path


class DevPsmRLMixin:
    def _add_ground(self,b):
        import newton
        first=b.shape_count
        self.plane_bodies=self._add_asset(b,'plane/plane.urdf',(0,0,-.001),scale=1.)
        if not hasattr(b,'surrol_shape_texture_overrides'):b.surrol_shape_texture_overrides={}
        for i in range(first,b.shape_count):
            if b.shape_flags[i]&newton.ShapeFlags.VISIBLE:
                b.surrol_shape_texture_overrides[i]=str(asset_path('texture/wood.jpg','dev'))

    def reset(self,seed=None):
        # The pinned base constructs without settling; reset settles 60 ticks.
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        self.psm_1_matrices=[]
        self.psm_1_jaw=[]
        return super().reset(seed=seed)

    def _action_target(self,eef,action):
        return dev_rl_psm_action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),
            action,self.workspace_limits1,self.locked_angles,source_module='psm_env_RL',
            scale=self.SCALING,block_gripper=self.block_gripper)

    def _set_action(self,action):
        a=np.asarray(action,dtype=float).copy()
        if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected finite action (5,)')
        if self.lock_yaw:a[3]=0.
        eef=self.robot.link_pose('psm_tool_yaw_link')
        position,angles,_=self._action_target(eef,a)
        world=np.eye(4);world[:3,3]=position
        world[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
        result=super()._set_action(a)
        # Source records the commanded RCM pose and original jaw scalar before
        # forcing a blocked gripper closed. Record only accepted commands.
        tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
        rcm=self.kinematics.forward({})['psm_remote_center_link']
        target=np.linalg.inv(rcm)@world@tool;target[:3,3]/=self.SCALING
        self.psm_1_matrices.append(target)
        self.psm_1_jaw.append(float(a[4]))
        return result

    def step(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected finite action (5,)')
        return super().step(np.clip(a,-1.,1.))

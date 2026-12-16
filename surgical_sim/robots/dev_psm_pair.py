"""Dev RL bimanual action/recording contract with distinct source assets."""
import numpy as np
from scipy.spatial.transform import Rotation
from .psm_pair import PsmPair
from surgical_sim.tasks.contracts import dev_rl_psm_action_target
from surgical_sim.robots.rotations import bullet_euler


class DevRLPsmPair(PsmPair):
    ASSET_SOURCE='dev'
    SOURCE_PARENT='psm_env_RL'

    def __init__(self,*args,**kwargs):
        self.psm_1_matrices=[];self.psm_2_matrices=[]
        self.psm_1_jaw=[];self.psm_2_jaw=[]
        super().__init__(*args,**kwargs)

    def _action_target(self,pose,action,arm,block_gripper):
        return dev_rl_psm_action_target(pose[:3],Rotation.from_quat(pose[3:]).as_euler('xyz'),
            action,self.workspace[arm],self.locked_angles[arm],source_module=self.SOURCE_PARENT,
            scale=self.scale,mode=self.mode,block_gripper=block_gripper)

    def apply_action(self,action,block_gripper=False):
        action=np.asarray(action,float)
        if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected finite action (10,)')
        targets=[]
        for arm,prefix in enumerate(self.prefixes):
            position,angles,_=self._action_target(self.robot.link_pose(prefix+'_tool_yaw_link'),
                action[5*arm:5*arm+5],arm,block_gripper)
            world=np.eye(4);world[:3,3]=position;world[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
            tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
            rcm=self.kinematics[arm].forward({})['psm_remote_center_link']
            target=np.linalg.inv(rcm)@world@tool;target[:3,3]/=self.scale;targets.append(target)
        result=super().apply_action(action,block_gripper=block_gripper)
        for arm,target in enumerate(targets):
            getattr(self,f'psm_{arm+1}_matrices').append(target)
            getattr(self,f'psm_{arm+1}_jaw').append(float(action[5*arm+4]))
        return result

    def observation(self):
        result=super().observation()
        for arm,prefix in enumerate(self.prefixes):
            result[7*arm+3:7*arm+6]=bullet_euler(self.robot.link_pose(prefix+'_tool_yaw_link')[3:])
        return result


class DevRL2PsmPair(DevRLPsmPair):
    """RL_2 uses the PSM_RL asset and 20-degree yaw, without command recording."""
    ROBOT_URDF='psm/psm_RL.urdf'
    SOURCE_PARENT='psm_env_RL_2'
    apply_action=PsmPair.apply_action

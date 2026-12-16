"""Computed original Pick and Place scenes with source five-value yaw control."""
import numpy as np
from scipy.spatial.transform import Rotation
from .pick_place_full_scene import PickPlaceFullScene
from surgical_sim.tasks import pick_place_org as contracts
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.robots.source_ik import psm_source_ik


class PickPlaceOrgScene(PickPlaceFullScene):
    def __init__(self,*,variant='original',seed=0,rng=None):
        super().__init__(variant=variant,seed=seed,rng=rng)

    def _make_layout(self,rng,variant):return contracts.layout(rng,variant=variant)
    def _marker_scale(self):return .0001

    def command_full_dof(self,*args,**kwargs):
        raise NotImplementedError('Original variants use command_action with five yaw/jaw values')

    def command_action(self,action,*,block_gripper=False):
        pose=self.robot.link_pose('psm_tool_yaw_link')
        position,angles,jaw=contracts.action_target(pose[:3],bullet_euler(pose[3:]),action,
            [-np.pi/2,0.,0.],block_gripper=block_gripper)
        target=np.eye(4);target[:3,3]=position;target[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
        measured=self.robot.measured_joints()
        result=psm_source_ik(self.kinematics,'psm_tool_yaw_link',target,self.ACTIVE,[measured[name] for name in self.ACTIVE])
        self.robot.command({**result['positions'],'psm_tool_gripper1_joint':-jaw/2},check_limits=False)
        return result

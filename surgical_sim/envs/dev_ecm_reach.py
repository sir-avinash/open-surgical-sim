"""Experimental Dev ECMReach with distinct reset and auxiliary command APIs."""
import numpy as np
from .ecm_reach import ECMReach
from .psm import PsmEnv
from .dev_psm_rl import DevPsmRLMixin
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.robots.source_ik import source_arm_ik


class DevECMReach(ECMReach):
    ASSET_SOURCE='dev'
    QPOS_ECM=(0.,.6,.04,0.)
    ACTION_ECM_SIZE=3
    _add_asset=PsmEnv._add_asset

    def __init__(self,seed=None,controller_factory=CoupledContactMotor):
        super().__init__(seed=seed,controller_factory=controller_factory)

    def reset(self,seed=None):
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def _scene(self,b):
        DevPsmRLMixin._add_ground(self,b)
        self.source_bodies={0:self.plane_bodies,
            1:{name.split('/')[-1]:i for i,name in enumerate(b.body_label)
               if name.split('/')[-1].startswith('ecm_')}}

    def _setup_robot(self):
        target=np.eye(4);target[:3,3]=[self.workspace_limits[0].mean(),self.workspace_limits[1].mean(),self.workspace_limits[2,1]]
        ik=source_arm_ik(self.kinematics,'ecm_end_link',target,self.active,np.zeros(4),position_only=True)
        self.robot.reset_joint(ik['positions'])

    def _apply_action(self,action):
        target=np.eye(4)
        target[:3,3]=self.robot.link_pose('ecm_tool_link')[:3]+self.rcm[:3,:3]@action*.01
        measured=self.robot.measured_joints()
        ik=source_arm_ik(self.kinematics,'ecm_end_link',target,self.active,[measured[n] for n in self.active],position_only=True)
        return dict(ik_position_error=ik['position_error'],**self._command_source_joints([ik['positions'][n] for n in self.active]))

    def _set_action_ecm(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError('Expected finite ECM action (3,)')
        return self._apply_action(a)

    command_ecm=_set_action_ecm

    def _reset_ecm_pos(self):
        self.robot.reset_arm_joints('ecm',dict(zip(self.active,self.QPOS_ECM)))

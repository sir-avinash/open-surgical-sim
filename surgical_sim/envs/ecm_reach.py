"""SurRoL main a903fa6 ECMReach task (MIT); Newton runtime."""
import numpy as np
from .ecm import EcmEnv


class ECMReach(EcmEnv):
    def _setup_robot(self):
        target = np.eye(4);target[:3,3] = [.5,0,.7]
        ik = self.kinematics.inverse('ecm_end_link',target,self.active,[0,0,.05,0],position_only=True)
        if not ik['success']:raise RuntimeError(f'Initial ECM IK failed: {ik}')
        self.robot.reset_joint(ik['positions'])

    def _sample_goal(self):
        return self.rng.rand(3)*np.diff(self.workspace_limits,axis=1).ravel()+self.workspace_limits[:,0]

    def get_oracle_action(self, obs):
        delta = self.rcm[:3,:3].T@(obs['desired_goal']-obs['achieved_goal'])/.01
        return .2*delta/max(1.,np.abs(delta).max())

    def _apply_action(self, action):
        target = np.eye(4)
        target[:3,3] = self.robot.link_pose('ecm_tool_link')[:3]+self.rcm[:3,:3]@action*.01
        measured = self.robot.measured_joints()
        ik = self.kinematics.inverse('ecm_end_link',target,self.active,[measured[n] for n in self.active],position_only=True)
        if not ik['success']:raise RuntimeError(f'ECM action IK failed: {ik}')
        self.robot.command(ik['positions'])
        return {'ik_position_error':ik['position_error']}

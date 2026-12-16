"""SurRoL main MisOrient task (MIT); Newton runtime with an optional main ECM camera adapter."""
import numpy as np
from scipy.spatial.transform import Rotation
from .ecm import EcmEnv
from surgical_sim.tasks.misorientation import misorientation


class MisOrient(EcmEnv):
    ACTION_SIZE=1
    OBSERVATION_SIZE=9
    GOAL_SIZE=1
    DISTANCE_THRESHOLD=.01
    WORKSPACE_LIMITS=((-0.6,.4),(-.8,.8),(.02,.02))

    def _setup_robot(self):
        # Source records the zero-joint camera before randomized reset.
        self.cam_nof=self.kinematics.forward({})['ecm_tip_link'].copy()
        low=np.array([np.deg2rad(-90)/2,np.deg2rad(-45)/2,0,np.deg2rad(-90)/2])
        high=np.array([np.deg2rad(90)/2,np.deg2rad(66.4)/2,.24,np.deg2rad(90)/2])
        self.initial_joints=self.rng.uniform(low,high)
        self.robot.reset_joint(dict(zip(self.active,self.initial_joints)))

    def _sample_goal(self):return np.zeros(1)

    def _tip_matrix(self):
        pose=self.robot.link_pose('ecm_tip_link')
        matrix=np.eye(4);matrix[:3,3]=pose[:3]
        matrix[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix()
        return matrix

    def _get_obs(self):
        obs=super()._get_obs()
        tip=self._tip_matrix()
        obs['observation']=np.r_[obs['observation'],Rotation.from_matrix(tip[:3,:3]).as_euler('xyz')]
        obs['achieved_goal']=misorientation(tip,self.cam_nof)
        return obs

    def get_oracle_action(self, obs):
        return np.clip(misorientation(self._tip_matrix(),self.cam_nof)/np.deg2rad(3),-1,1)*.3

    def _apply_action(self, action):
        # Source incremental joint command starts from all measured DoF,
        # including the three coordinates not directly changed by this action.
        measured=self.robot.measured_joints()
        command={name:measured[name] for name in self.active}
        command['ecm_tool_joint']+=float(action[0])*np.deg2rad(3)
        # The source wrapper accepts unbounded roll targets although the URDF
        # retains finite physical stops. Reject the whole command if another
        # coordinate violates wrapper limits, without changing motor targets.
        return self._command_source_joints([command[n] for n in self.active])

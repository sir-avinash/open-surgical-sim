"""Two source PSMs sharing Newton contact state and a ten-value action interface.

This is the control foundation for bimanual tasks, not a complete task environment.
Source placements and action semantics: SurRoL main PsmsEnv, MIT.
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.tasks.contracts import psm_action_target


class PsmPair:
    ASSET_SOURCE='main'
    ROBOT_URDF='psm/psm.urdf'
    active=['psm_'+n+'_joint' for n in ['yaw','pitch_end','main_insertion','tool_roll','tool_pitch','tool_yaw']]
    prefixes=('psm','psm2')

    def __init__(self,scale=5.,workspace_limits=None,mode='yaw',scene_builder=None,
                 controller_factory=CoupledContactMotor,ecm_base_transform=None):
        if mode not in ('yaw','pitch'):raise ValueError(mode)
        self.scale=scale;self.mode=mode
        if workspace_limits is None:
            workspace_limits=[[[.50,.60],[0,.05],[.675,.745]],[[.50,.60],[-.05,0],[.675,.745]]]
        self.workspace=(np.asarray(workspace_limits,float)+np.array([0,0,.0102])[None,:,None])*scale
        if self.workspace.shape!=(2,3,2) or not np.isfinite(self.workspace).all() or np.any(self.workspace[:,:,0]>self.workspace[:,:,1]):
            raise ValueError('Expected two finite 3-by-2 workspaces')
        self.bases=[];self.kinematics=[];self.locked_angles=[];self.tip_to_eef=[]
        transforms=[]
        for y,yaw in [(.24,-110),(-.24,-70)]:
            base=np.eye(4);base[:3,3]=np.array([.05,y,.8524])*scale
            rotation=Rotation.from_euler('z',np.deg2rad(yaw))
            base[:3,:3]=rotation.as_matrix();self.bases.append(base)
            transforms.append(wp.transform(base[:3,3],rotation.as_quat()))
            kin=UrdfKinematics(asset_path(self.ROBOT_URDF,self.ASSET_SOURCE),scale=scale,base_pose=base)
            self.kinematics.append(kin)
            fk=kin.forward({})
            self.tip_to_eef.append(np.linalg.inv(fk['psm_tool_tip_link'])@fk['psm_tool_yaw_link'])
            initial=Rotation.from_matrix(fk['psm_tool_yaw_link'][:3,:3]).as_euler('xyz')
            # Source PsmEnv and PsmsEnv use opposite fixed roll/yaw for pitch.
            pitch_lock=[0,initial[1],-np.pi/2] if len(self.locked_angles)==0 else [-np.pi,initial[1],np.pi/2]
            self.locked_angles.append(np.array([-np.pi/2,0,initial[2]]) if mode=='yaw' else np.array(pitch_lock))
        self.robot=NewtonRobot('psm',source=self.ASSET_SOURCE,robot_urdf=self.ROBOT_URDF,scale=scale,base_transform=transforms[0],
            secondary_base_transform=transforms[1],scene_builder=scene_builder,ecm_base_transform=ecm_base_transform)
        positions=[[self.workspace[0,0,0],self.workspace[0,1,1],self.workspace[0,2,1]],
                   [self.workspace[1,0,0],self.workspace[1,1,0],self.workspace[1,2,1]]]
        self.reset_positions(positions)
        if controller_factory is not None:controller_factory(self.robot)

    def _rename(self,positions,arm):
        return {name.replace('psm_',self.prefixes[arm]+'_',1):value for name,value in positions.items()}

    def eef_from_tip(self,position,orientation,arm=0):
        """World tool-tip pose to world wrist pose using the source fixed joint."""
        tip=np.eye(4);tip[:3,3]=position;tip[:3,:3]=Rotation.from_quat(orientation).as_matrix()
        return tip@self.tip_to_eef[arm]

    def reset_positions(self,positions,orientation=(.5,.5,-.5,-.5)):
        positions=np.asarray(positions,float)
        if positions.shape!=(2,3) or not np.isfinite(positions).all():raise ValueError('Expected two finite positions')
        commands={}
        for arm in range(2):
            target=np.eye(4);target[:3,3]=positions[arm];target[:3,:3]=Rotation.from_quat(orientation).as_matrix()
            ik=self.kinematics[arm].inverse('psm_tool_yaw_link',target,self.active,[0,0,.1*self.scale,0,0,0])
            if not ik['success']:raise RuntimeError(f'Arm {arm+1} reset IK failed: {ik}')
            commands.update(self._rename(ik['positions'],arm))
        self.robot.reset_joint(commands)

    def apply_action(self,action,block_gripper=False):
        action=np.asarray(action,float)
        if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected a finite ten-value action')
        measured=self.robot.measured_joints();commands={};errors=[]
        for arm,prefix in enumerate(self.prefixes):
            pose=self.robot.link_pose(prefix+'_tool_yaw_link')
            position,angles,jaw=self._action_target(pose,action[arm*5:arm*5+5],arm,block_gripper)
            target=np.eye(4);target[:3,3]=position;target[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
            seed=[measured[name.replace('psm_',prefix+'_',1)] for name in self.active]
            ik=self.kinematics[arm].inverse('psm_tool_yaw_link',target,self.active,seed)
            if not ik['success']:raise RuntimeError(f'Arm {arm+1} action IK failed: {ik}')
            commands.update(self._rename(ik['positions'],arm))
            commands[prefix+'_tool_gripper1_joint']=-jaw/2
            errors.append(ik['position_error'])
        # Neither arm receives a new target if the other arm's IK fails.
        self.robot.command(commands)
        return {'ik_position_errors':errors}

    def _action_target(self,pose,action,arm,block_gripper):
        return psm_action_target(pose[:3],Rotation.from_quat(pose[3:]).as_euler('xyz'),
            action,self.workspace[arm],self.locked_angles[arm],
            scale=self.scale,mode=self.mode,block_gripper=block_gripper)

    def observation(self):
        states=[];joints=self.robot.measured_joints()
        for prefix in self.prefixes:
            pose=self.robot.link_pose(prefix+'_tool_yaw_link')
            states.append(np.r_[pose[:3],Rotation.from_quat(pose[3:]).as_euler('xyz'),
                -joints[prefix+'_tool_gripper1_joint']+joints[prefix+'_tool_gripper2_joint']])
        return np.concatenate(states).astype(np.float64)

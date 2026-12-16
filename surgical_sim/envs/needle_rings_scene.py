"""Unregistered dynamic NeedleRings scene with two PSMs and a commanded ECM.

Authored from pinned Dev source, not from recorded joint snapshots. This is
scene/control infrastructure; rewards, attachment lifecycle and full task
rollouts are not implemented here.
"""
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.robots.source_ik import psm_source_ik
from surgical_sim.tasks.needle_rings import action_targets


class NeedleRingsScene:
    ASSET_SOURCE='dev'
    SCALING=5.
    RING_CENTERS=((2.7,-.2),(2.7,0),(2.7,.2),(2.93,-.2),(2.93,0),(2.93,.2))
    NEEDLE_SCALE=2.1
    ACTIVE=PsmEnv.active
    BASES=((.05,.24,.8524,-110),(.05,-.24,.8524,-70))
    WORKSPACES=np.array([[[.50,.60],[0,.05],[.676,.735]],[[.50,.60],[-.05,0],[.676,.735]]])

    def __init__(self):
        self.workspace=(self.WORKSPACES+np.array([0,0,.0102])[None,:,None])*5
        self.source_bodies={};self.kinematics=[];transforms=[]
        for base in self.BASES:
            frame=np.eye(4);frame[:3,3]=np.array(base[:3])*5
            frame[:3,:3]=Rotation.from_euler('z',base[3],degrees=True).as_matrix()
            transforms.append(wp.transform(frame[:3,3],Rotation.from_matrix(frame[:3,:3]).as_quat()))
            self.kinematics.append(UrdfKinematics(asset_path('psm/psm.urdf','dev'),scale=5.,base_pose=frame))
        self.locked_angles=[]
        for kin in self.kinematics:
            initial=kin.forward({})['psm_tool_yaw_link']
            self.locked_angles.append([-np.pi/2,0.,Rotation.from_matrix(initial[:3,:3]).as_euler('xyz')[2]])
        self.robot=NewtonRobot('psm',source='dev',scale=5.,base_transform=transforms[0],
            secondary_base_transform=transforms[1],ecm_base_transform=wp.transform((.75,0,4.262),(0,0,0,1)),
            scene_builder=self._scene,contact_profile=MatchBoardContactProfile(jaw_box_margin=.001))
        for source_id,prefix in ((1,'psm'),(4,'psm2'),(5,'ecm')):
            self.source_bodies[source_id]={name.replace('psm2_','psm_',1):body for name,body in self.robot.bodies.items() if name.startswith(prefix+'_')}
        commands={'ecm_yaw_joint':0.,'ecm_pitch_end_joint':.6,'ecm_main_insertion_joint':.2,'ecm_tool_joint':0.}
        self.initial_ik=[]
        for arm,workspace in enumerate(self.workspace):
            target=np.eye(4);target[:3,3]=[workspace[0,0],workspace[1,1 if arm==0 else 0],workspace[2,1]]
            target[:3,:3]=Rotation.from_quat([.5,.5,-.5,-.5]).as_matrix()
            result=psm_source_ik(self.kinematics[arm],'psm_tool_yaw_link',target,self.ACTIVE,np.zeros(6))
            self.initial_ik.append(result);commands.update(self._names(result['positions'],arm))
        self.robot.reset_joint(commands)
        controller=WarpCoupledContactMotor(self.robot)
        # Dev PSM jaws specify spinning friction 1.0; imported material values
        # must also participate in the source multibody contact row solve.
        controller.spinning_friction=True

    @staticmethod
    def _names(values,arm):
        return {name.replace('psm_','psm2_',1) if arm else name:value for name,value in values.items()}

    def _add(self,b,source_id,path,position,rotation=(0,0,0,1),floating=False,scale=5.):
        first_joint=b.joint_count;first_body=b.body_count
        bodies=PsmEnv._add_asset(self,b,path,position,rotation,floating,scale)
        for index in range(first_joint,b.joint_count):b.joint_label[index]=f'source{source_id}/'+b.joint_label[index].split('/')[-1]
        for index in range(first_body,b.body_count):b.body_label[index]=f'source{source_id}/'+b.body_label[index].split('/')[-1]
        self.source_bodies[source_id]=bodies

    def _marker_position(self):return np.zeros(3)

    def _scene(self,b):
        self._add(b,0,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add(b,2,'table/table.urdf',[2.5,0,.005])
        self._add(b,3,'sphere/sphere.urdf',self._marker_position())
        self._add(b,6,'tray/tray_pad.urdf',[2.75,0,3.3755])
        rotation=Rotation.from_euler('xyz',[1.57,0,-1]).as_quat()
        for source_id,(x,y) in enumerate(self.RING_CENTERS,7):
            asset='ring_cyl/ring_cyl'+('_yellow' if source_id>=10 else '')+'.urdf'
            self._add(b,source_id,asset,[x,y,3.405],rotation,scale=.03)
        workspace=self.workspace[1]
        position=[workspace[0].mean()+.03,workspace[1].mean()+.225,workspace[2,0]+.01]
        self._add(b,13,'needle/needle_40mm.urdf',position,Rotation.from_euler('z',.15*np.pi).as_quat(),True,scale=self.NEEDLE_SCALE)
        objects={body for source_id,bodies in self.source_bodies.items() if source_id>=6 for body in bodies.values()}
        for index,body in enumerate(b.shape_body):
            if body in objects and b.shape_type[index]==newton.GeoType.MESH and b.shape_flags[index]&newton.ShapeFlags.COLLIDE_SHAPES:
                b.shape_type[index]=newton.GeoType.CONVEX_MESH

    def command_action(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected finite action (10,)')
        poses=[self.robot.link_pose(prefix+'_tool_yaw_link') for prefix in ('psm','psm2')]
        targets=action_targets([pose[:3] for pose in poses],[Rotation.from_quat(pose[3:]).as_euler('xyz') for pose in poses],
                               np.clip(action,-1,1),self.workspace,self.locked_angles)
        commands={};results=[];measured=self.robot.measured_joints()
        for arm,(position,angles,jaw) in enumerate(targets):
            target=np.eye(4);target[:3,3]=position;target[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
            initial=[measured[name] for name in self._names(dict.fromkeys(self.ACTIVE),arm)]
            result=psm_source_ik(self.kinematics[arm],'psm_tool_yaw_link',target,self.ACTIVE,initial)
            commands.update(self._names(result['positions'],arm))
            commands.update(self._names({'psm_tool_gripper1_joint':-jaw/2},arm));results.append(result)
        self.robot.command(commands,check_limits=False)
        return results

    def command_full_dof(self,right_action,right_orientation,left_action,left_orientation):
        """Submit the Dev matrix-input control branch; no hardware or stepping."""
        from surgical_sim.tasks.full_dof import full_dof_targets
        poses=[];rcms=[];converters=[]
        tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
        for prefix,kin in zip(('psm','psm2'),self.kinematics):
            actual=self.robot.link_pose(prefix+'_tool_yaw_link')
            world=np.eye(4);world[:3,3]=actual[:3];world[:3,:3]=Rotation.from_quat(actual[3:]).as_matrix();poses.append(world)
            rcm=kin.forward({})['psm_remote_center_link'];rcms.append(rcm)
            def convert(world,rcm=rcm):
                target=np.linalg.inv(rcm)@world@tool
                target[:3,3]/=self.SCALING
                return target
            converters.append(convert)
        targets=full_dof_targets(poses,[right_action,left_action],[right_orientation,left_orientation],self.workspace,converters)
        commands={};results=[];measured=self.robot.measured_joints()
        for arm,(local,jaw) in enumerate(targets):
            target=local@np.linalg.inv(tool);target[:3,3]*=self.SCALING;target=rcms[arm]@target
            initial=[measured[name] for name in self._names(dict.fromkeys(self.ACTIVE),arm)]
            result=psm_source_ik(self.kinematics[arm],'psm_tool_yaw_link',target,self.ACTIVE,initial)
            commands.update(self._names(result['positions'],arm));commands.update(self._names({'psm_tool_gripper1_joint':-jaw/2},arm));results.append(result)
        self.robot.command(commands,check_limits=False)
        return results

    def command_ecm(self,action):
        """Original RCM translation command; submit targets without stepping.

        The source scales by .01*SCALING in normalized RCM coordinates, then
        scales again on conversion to world coordinates. Preserve both factors.
        """
        from surgical_sim.robots.source_ik import source_arm_ik
        action=np.asarray(action,dtype=float)
        if action.shape!=(3,) or not np.isfinite(action).all():raise ValueError('Expected finite ECM action (3,)')
        base=np.eye(4);base[:3,3]=[.75,0,4.262]
        kin=UrdfKinematics(asset_path('ecm/ecm.urdf','dev'),scale=5.,base_pose=base)
        rcm=kin.forward({})['ecm_remote_center_link']
        pose=self.robot.link_pose('ecm_end_link')
        target=np.eye(4);target[:3,3]=pose[:3]+rcm[:3,:3]@(action*.01*self.SCALING**2)
        active=['ecm_'+name+'_joint' for name in ('yaw','pitch_end','main_insertion','tool')]
        measured=self.robot.measured_joints()
        result=source_arm_ik(kin,'ecm_end_link',target,active,[measured[name] for name in active],position_only=True)
        self.robot.command(result['positions'],check_limits=False)
        return result

    def close(self):self.robot=None

"""Computed Newton scene for the unregistered Dev BiPegBoardFullDof task.

Scene and explicit matrix motor commands only; no task or grasp lifecycle.
"""
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .needle_rings_scene import NeedleRingsScene
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.robots.source_ik import psm_source_ik
from surgical_sim.tasks import peg_board_full as contracts


class PegBoardFullScene(NeedleRingsScene):
    BASES=contracts.BASES
    WORKSPACES=contracts.WORKSPACES

    def __init__(self,*,target_index):
        self.layout=contracts.layout(target_index=target_index)
        self.workspace=self.layout['workspace'];self.source_bodies={};self.kinematics=[]
        transforms=[]
        for base in self.BASES:
            frame=np.eye(4);frame[:3,3]=np.asarray(base[:3])*self.SCALING
            frame[:3,:3]=Rotation.from_euler('z',base[3],degrees=True).as_matrix()
            transforms.append(wp.transform(frame[:3,3],Rotation.from_matrix(frame[:3,:3]).as_quat()))
            self.kinematics.append(UrdfKinematics(asset_path('psm/psm.urdf','dev'),scale=self.SCALING,base_pose=frame))
        self.robot=NewtonRobot('psm',source='dev',scale=self.SCALING,base_transform=transforms[0],
            secondary_base_transform=transforms[1],
            ecm_base_transform=wp.transform(self.layout['ecm_position']*self.SCALING,(0,0,0,1)),
            scene_builder=self._scene,contact_profile=MatchBoardContactProfile(jaw_box_margin=.001))
        for source_id,prefix in ((1,'psm'),(4,'psm2'),(5,'ecm')):
            self.source_bodies[source_id]={name.replace('psm2_','psm_',1):body
                for name,body in self.robot.bodies.items() if name.startswith(prefix+'_')}
        commands=dict(zip(('ecm_yaw_joint','ecm_pitch_end_joint','ecm_main_insertion_joint','ecm_tool_joint'),self.layout['ecm_joints']))
        # Arm.reset_joint scales the source's normalized prismatic coordinate.
        commands['ecm_main_insertion_joint']*=self.SCALING
        self.initial_ik=[]
        for arm,kin in enumerate(self.kinematics):
            target=np.eye(4);target[:3,3]=self.layout['eef_positions'][arm]
            target[:3,:3]=Rotation.from_quat(self.layout['eef_rotations'][arm]).as_matrix()
            result=psm_source_ik(kin,'psm_tool_yaw_link',target,self.ACTIVE,np.zeros(6))
            self.initial_ik.append(result);commands.update(self._names(result['positions'],arm))
        self.robot.reset_joint(commands)
        controller=WarpCoupledContactMotor(self.robot)
        # The Dev PSM jaw URDF specifies nonzero spinning friction.
        controller.spinning_friction=True
        self.rigid_ids=self.layout['rigid_ids'].copy()

    def _scene(self,b):
        self._add(b,0,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add(b,2,'table/table.urdf',[2.5,0,.005])
        self._add(b,3,'sphere/sphere.urdf',self._marker_position())
        for row in self.layout['objects']:
            first_shape=b.shape_count
            self._add(b,row['source_id'],row['asset'],row['position'],row['rotation'],not row['fixed'],row['scale'])
            for index in range(first_shape,b.shape_count):
                if row['rgba'] is not None:b.shape_color[index]=row['rgba'][:3]
                if row['texture'] is not None and b.shape_flags[index]&newton.ShapeFlags.VISIBLE:
                    if not hasattr(b,'surrol_shape_texture_overrides'):b.surrol_shape_texture_overrides={}
                    b.surrol_shape_texture_overrides[index]=str(asset_path(row['texture'],'dev'))
                    if row['asset'].endswith(('upper_nut.urdf','lower_nut.urdf')):
                        # Pinned OBJ files have no vt data; Bullet uses (0.5, 0.5).
                        if not hasattr(b,'surrol_shape_uv_defaults'):b.surrol_shape_uv_defaults={}
                        b.surrol_shape_uv_defaults[index]=(.5,.5)
                if b.shape_type[index]==newton.GeoType.MESH and b.shape_flags[index]&newton.ShapeFlags.COLLIDE_SHAPES:
                    b.shape_type[index]=newton.GeoType.CONVEX_MESH

    def command_action(self,action):
        raise NotImplementedError('Use command_full_dof with paired actions and explicit orientations')

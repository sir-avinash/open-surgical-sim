"""Computed PSM/ECM scenes for unregistered Dev Pick and Place variants.

Scene and motor control only. Task stepping, attachment lifecycle, reward and
rendering are not implemented here; source frames are reference measurements.
"""
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from .needle_rings_scene import NeedleRingsScene
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.robots.source_ik import psm_source_ik
from surgical_sim.tasks.pick_place_full import layout
from surgical_sim.tasks.full_dof import single_full_dof_target


class PickPlaceFullScene:
    ASSET_SOURCE='dev'
    SCALING=5.
    ACTIVE=PsmEnv.active
    _add=NeedleRingsScene._add
    command_ecm=NeedleRingsScene.command_ecm
    close=NeedleRingsScene.close

    def __init__(self,*,variant='full-dof',seed=0,rng=None):
        self.variant=variant;self.rng=np.random.RandomState(seed) if rng is None else rng
        self.layout=self._make_layout(self.rng,variant)
        self.workspace=self.layout['workspace'];self.source_bodies={}
        base=np.eye(4);base[:3,3]=np.array([.05,.24,.8524])*5
        base[:3,:3]=Rotation.from_euler('z',-110,degrees=True).as_matrix()
        self.kinematics=UrdfKinematics(asset_path('psm/psm.urdf','dev'),scale=5.,base_pose=base)
        self.robot=NewtonRobot('psm',source='dev',scale=5.,
            base_transform=wp.transform(base[:3,3],Rotation.from_matrix(base[:3,:3]).as_quat()),
            ecm_base_transform=wp.transform((.75,0,4.262),(0,0,0,1)),scene_builder=self._scene,
            contact_profile=self._contact_profile())
        for source_id,prefix in ((1,'psm'),(4,'ecm')):
            self.source_bodies[source_id]={name:body for name,body in self.robot.bodies.items() if name.startswith(prefix+'_')}
        target=np.eye(4);target[:3,3]=self.layout['eef_position']
        target[:3,:3]=Rotation.from_quat(self.layout['eef_rotation']).as_matrix()
        self.initial_ik=psm_source_ik(self.kinematics,'psm_tool_yaw_link',target,self.ACTIVE,np.zeros(6))
        commands={**self.initial_ik['positions'],**dict(zip(
            ('ecm_yaw_joint','ecm_pitch_end_joint','ecm_main_insertion_joint','ecm_tool_joint'),self.layout['ecm_joints']))}
        commands['ecm_main_insertion_joint']*=self.SCALING
        self.robot.reset_joint(commands)
        controller=WarpCoupledContactMotor(self.robot)
        # The Dev PSM jaw URDF specifies nonzero spinning friction.
        controller.spinning_friction=True
        self.rigid_ids=[index for index,row in enumerate(self.layout['objects'],5) if not row['fixed'] and row['tracked']]

    def _contact_profile(self):return MatchBoardContactProfile(jaw_box_margin=.001)

    def _make_layout(self,rng,variant):return layout(rng,variant=variant)

    def _marker_scale(self):return 1.e-8 if self.variant=='full-dof' else 5.

    def _scene(self,b):
        self._add(b,0,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add(b,2,'table/table.urdf',[2.5,0,.005])
        self._add(b,3,'sphere/sphere.urdf',self._marker_position(),scale=self._marker_scale())
        for source_id,row in enumerate(self.layout['objects'],5):
            first_shape=b.shape_count
            self._add(b,source_id,row['asset'],row['position'],row['rotation'],not row['fixed'],row['scale'])
            for index in range(first_shape,b.shape_count):
                if row['green']:b.shape_color[index]=(0.,1.,0.)
                if b.shape_type[index]==newton.GeoType.MESH and b.shape_flags[index]&newton.ShapeFlags.COLLIDE_SHAPES:
                    b.shape_type[index]=newton.GeoType.CONVEX_MESH

    def _marker_position(self):return np.zeros(3)

    def current_rcm_pose(self):
        actual=self.robot.link_pose('psm_tool_yaw_link')
        world=np.eye(4);world[:3,3]=actual[:3];world[:3,:3]=Rotation.from_quat(actual[3:]).as_matrix()
        return self._world_to_rcm(world)

    def _world_to_rcm(self,world):
        tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
        rcm=self.kinematics.forward({})['psm_remote_center_link']
        local=np.linalg.inv(rcm)@world@tool;local[:3,3]/=self.SCALING
        return local

    def command_full_dof(self,action,orientation,*,block_gripper=False):
        """Set motor targets without advancing or overwriting physical state."""
        actual=self.robot.link_pose('psm_tool_yaw_link')
        world=np.eye(4);world[:3,3]=actual[:3];world[:3,:3]=Rotation.from_quat(actual[3:]).as_matrix()
        local,jaw=single_full_dof_target(world,action,orientation,self.workspace,self._world_to_rcm,block_gripper=block_gripper)
        tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
        target=local@np.linalg.inv(tool);target[:3,3]*=self.SCALING
        target=self.kinematics.forward({})['psm_remote_center_link']@target
        measured=self.robot.measured_joints()
        result=psm_source_ik(self.kinematics,'psm_tool_yaw_link',target,self.ACTIVE,[measured[name] for name in self.ACTIVE])
        self.robot.command({**result['positions'],'psm_tool_gripper1_joint':-jaw/2},check_limits=False)
        return result

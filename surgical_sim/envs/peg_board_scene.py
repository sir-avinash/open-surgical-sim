"""Unregistered Dev Peg Board geometry scene; handoff dynamics are pending."""
import xml.etree.ElementTree as ET
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.tasks.peg_board_bimanual_rl import sample_layout
from surgical_sim.tasks import peg_board_bimanual_rl as contracts


class PegBoardScene:
    ASSET_SOURCE='dev'
    SCALING=5.
    CONTACT_PROFILE=MatchBoardContactProfile()
    CONVEX_TASK_COLLISIONS=True
    SOURCE_ACTION_IK=False
    BASES=((.05,.25,.8224,-110),(.05,-.26,.8524,-70))
    BOARD_POSITION=np.array([.55,0,.6861])*5
    ASSET_SCALE=.185
    ACTIVE=PsmEnv.active
    WORKSPACES=np.array([[[.47,.66],[0,.10],[.606,.785]],[[.47,.66],[-.15,0],[.606,.785]]])
    LOCKED_ANGLES=np.deg2rad([[-15,0,-180],[-90,0,0]])

    def __init__(self,seed=None,controller_factory=None,rng=None):
        if seed is not None and rng is not None:raise ValueError("Supply seed or rng, not both")
        self.rng=np.random.RandomState(seed) if rng is None else rng
        self.layout=sample_layout(self.rng,[7,8,9]);self.source_bodies={};self.spawn_poses={}
        transforms=[wp.transform(np.array(p[:3])*5,Rotation.from_euler('z',p[3],degrees=True).as_quat()) for p in self.BASES]
        self.robot=NewtonRobot('psm',source='dev',robot_urdf='psm/psm_RL.urdf',scale=5.,
            base_transform=transforms[0],secondary_base_transform=transforms[1],scene_builder=self._scene,
            contact_profile=self.CONTACT_PROFILE,compiler_zero_boxes=True)
        self.source_bodies[1]={name:body for name,body in self.robot.bodies.items() if name.startswith('psm_')}
        self.source_bodies[4]={name.replace('psm2_','psm_',1):body for name,body in self.robot.bodies.items() if name.startswith('psm2_')}
        self.workspace=(self.WORKSPACES+np.array([0,0,.0102])[None,:,None])*5
        self.kinematics=[]
        for base in self.BASES:
            frame=np.eye(4);frame[:3,3]=np.array(base[:3])*5
            frame[:3,:3]=Rotation.from_euler('z',base[3],degrees=True).as_matrix()
            self.kinematics.append(UrdfKinematics(asset_path('psm/psm_RL.urdf','dev'),scale=5.,base_pose=frame))
        self.reset_robots()
        if controller_factory is not None:controller_factory(self.robot)

    @staticmethod
    def _arm_names(values,arm):
        return {name.replace('psm_','psm2_',1) if arm else name:value for name,value in values.items()}

    def reset_robots(self):
        commands={};self.initial_ik=[];self.initial_targets=[]
        for arm,w in enumerate(self.workspace):
            target=np.eye(4);target[:3,3]=[w[0,0],w[1].mean(),w[2,1]]
            orientation=[0,0,1,0] if arm==0 else [.5,0,0,-.5]
            target[:3,:3]=Rotation.from_quat(orientation).as_matrix()
            result=self.kinematics[arm].inverse('psm_tool_yaw_link',target,self.ACTIVE,[0,0,.5,0,0,0])
            if not result['success']:raise RuntimeError(f'Peg Board arm {arm+1} reset IK failed: {result}')
            commands.update(self._arm_names(result['positions'],arm))
            commands.update(self._arm_names({'psm_tool_gripper1_joint':0.,'psm_tool_gripper2_joint':0.},arm))
            self.initial_ik.append(result);self.initial_targets.append(target)
        self.robot.reset_joint(commands)

    def command_action(self,action,*,block_gripper=False):
        """Set both motor targets atomically; does not step or attach objects."""
        poses=[self.robot.link_pose(prefix+'_tool_yaw_link') for prefix in ('psm','psm2')]
        targets=contracts.action_targets([p[:3] for p in poses],
            [Rotation.from_quat(p[3:]).as_euler('xyz') for p in poses],action,self.workspace,self.LOCKED_ANGLES,
            block_gripper=block_gripper)
        commands={};results=[];measured=self.robot.measured_joints()
        for arm,(position,angles,jaw) in enumerate(targets):
            target=np.eye(4);target[:3,3]=position;target[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
            names=self._arm_names({n:0 for n in self.ACTIVE},arm)
            initial=[measured[n] for n in names]
            if self.SOURCE_ACTION_IK:
                from surgical_sim.robots.source_ik import psm_source_ik
                result=psm_source_ik(self.kinematics[arm],'psm_tool_yaw_link',target,self.ACTIVE,initial)
            else:
                result=self.kinematics[arm].inverse('psm_tool_yaw_link',target,self.ACTIVE,initial)
                if not result['success']:raise RuntimeError(f'Peg Board arm {arm+1} action IK failed: {result}')
            commands.update(self._arm_names(result['positions'],arm))
            commands.update(self._arm_names({'psm_tool_gripper1_joint':-jaw/2,'psm_tool_gripper2_joint':jaw/2},arm))
            results.append(result)
        # Source submits finite IK candidates even outside authored target limits.
        # Newton physical joint constraints remain active.
        self.robot.command(commands,check_limits=not self.SOURCE_ACTION_IK)
        return results

    def _add(self,b,source_id,path,position,*,floating=False,scale=5.):
        first_body=b.body_count;first_joint=b.joint_count
        bodies=PsmEnv._add_asset(self,b,path,position,floating=floating,scale=scale)
        for i in range(first_body,b.body_count):b.body_label[i]=f'source{source_id}/'+b.body_label[i].split('/')[-1]
        for i in range(first_joint,b.joint_count):b.joint_label[i]=f'source{source_id}/'+b.joint_label[i].split('/')[-1]
        self.source_bodies[source_id]=bodies
        return bodies

    def _marker_position(self,fk,joints):
        # The geometry reference captures the source before its goal callback.
        return np.zeros(3)

    def _scene(self,b):
        path=asset_path('peg_board_bimanual/ring_peg.urdf','dev')
        frame=np.eye(4);frame[:3,3]=self.BOARD_POSITION
        fk=UrdfKinematics(path,scale=self.ASSET_SCALE,base_pose=frame).forward({})
        joints=ET.parse(path).findall('joint')
        if any(j.find('parent').get('link')!='baseLink' for j in joints):raise ValueError('Unexpected source peg topology')
        self._add(b,0,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add(b,2,'table/table.urdf',np.array([.5,0,.001])*5)
        self._add(b,3,'sphere/sphere.urdf',self._marker_position(fk,joints))
        self._add(b,5,'peg_board_bimanual/ring_board.urdf',self.BOARD_POSITION,scale=self.ASSET_SCALE)
        self._add(b,6,'peg_board_bimanual/ring_peg.urdf',self.BOARD_POSITION,scale=self.ASSET_SCALE)
        # All fourteen source joints are siblings; XML order is link-index order.
        for source_id,peg in zip((7,8,9),self.layout['spawn_pegs']):
            name=joints[peg].find('child').get('link')
            # Source getLinkState exposes link-frame positions as float32.
            position=fk[name][:3,3].astype(np.float32).astype(float)
            self.spawn_poses[source_id]=np.r_[position,[0,0,0,1]]
            bodies=self._add(b,source_id,'ring_peg_board_bimanual/ring.urdf',position,
                floating=True,scale=self.ASSET_SCALE)
            if source_id==8:
                for shape,body in enumerate(b.shape_body):
                    if body==bodies['baseLink']:
                        if b.shape_flags[shape]&newton.ShapeFlags.VISIBLE:b.shape_color[shape]=wp.vec3(1.,69/255,58/255)

        # Bullet's default URDF importer treats each authored mesh component
        # as a convex collider, including fixed board/peg components. Prepared
        # URDFs already retain those separate components and original vertices.
        if self.CONVEX_TASK_COLLISIONS:
            bodies={body for source_id in (5,6,7,8,9) for body in self.source_bodies[source_id].values()}
            for shape,body in enumerate(b.shape_body):
                if body in bodies and b.shape_type[shape]==newton.GeoType.MESH and b.shape_flags[shape]&newton.ShapeFlags.COLLIDE_SHAPES:
                    b.shape_type[shape]=newton.GeoType.CONVEX_MESH

    def step(self,action):
        raise NotImplementedError('Peg Board geometry only; source handoff runtime is pending')

    def close(self):self.robot=None

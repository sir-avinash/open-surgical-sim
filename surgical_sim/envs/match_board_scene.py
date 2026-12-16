"""Dev MatchBoardRL scene for import diagnostics; no contact task runtime yet."""
import numpy as np
import newton
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from .pick_and_place_scene import PickAndPlaceScene
from surgical_sim.tasks import match_board_rl as contracts
from surgical_sim.robots.rotations import bullet_euler


class MatchBoardScene(PickAndPlaceScene):
    # Unlike PickAndPlaceRL, the source RL base imports robots.psm, not psm_RL.
    ROBOT_URDF='psm/psm.urdf'
    CONTACT_PROFILE=MatchBoardContactProfile()

    def __init__(self,seed=None,controller_factory=None):
        from gymnasium import spaces
        PsmEnv.__init__(self,seed=seed,controller_factory=controller_factory)
        self.observation_space=spaces.Dict({
            'observation':spaces.Box(-np.inf,np.inf,shape=(20,),dtype=np.float64),
            'achieved_goal':spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64),
            'desired_goal':spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64)})
        # Source base constructor overwrites the setup threshold after construction.
        self.distance_threshold=.025

    def reset(self,seed=None):
        self.distance_threshold=.02
        return PsmEnv.reset(self,seed=seed)

    def _scene(self,b):
        self.plane_bodies=self._add_asset(b,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self.table_bodies=self._add_asset(b,'table/table.urdf',np.array([.5,0,.001])*5)
        self.goal_bodies=self._add_asset(b,'sphere/sphere.urdf',[0,0,0])
        self.ecm_bodies=self._add_asset(b,'ecm/ecm.urdf',np.array([.15,0,.8524])*5)
        initial={'ecm_yaw_joint':0.,'ecm_pitch_end_joint':.6,'ecm_main_insertion_joint':.2,'ecm_tool_joint':0.,
                 'ecm_pitch_front_joint':.6,'ecm_pitch_bottom_joint':-.6,'ecm_pitch_top_joint':-.6,'ecm_pitch_back_joint':.6}
        for j,name in enumerate(b.joint_label):
            name=name.split('/')[-1]
            if name in initial:
                q=b.joint_q_start[j];d=b.joint_qd_start[j]
                b.joint_q[q]=initial[name];b.joint_target_pos[d]=initial[name]
                b.joint_target_ke[d]=4000.;b.joint_target_kd[d]=400.
        self.tray_bodies=self._add_asset(b,'tray/tray.urdf',np.array([.55,0,.6751])*5)

        board_pos=np.array([.55,0,.6781])*5
        board_quat=Rotation.from_euler('x',1.57).as_quat()
        start=b.body_count;first_joint=b.joint_count
        self.board_bodies=self._add_asset(b,'match_board_rl/match_board.urdf',board_pos,board_quat,scale=.03)
        self._rename(b,start,first_joint,'board')
        self.object_spawn=contracts.sample_object(self.rng)
        self.object_name=self.object_spawn['object']
        start=b.body_count;first_joint=b.joint_count
        self.needle_bodies=self._add_asset(b,self.object_spawn['urdf'],self.object_spawn['position'],
            Rotation.from_euler('xyz',self.object_spawn['euler']).as_quat(),True,scale=self.object_spawn['scale'])
        self._rename(b,start,first_joint,'object')
        # Prepared URDF collisions retain the source's individual decomposed
        # parts. Treat each as a convex collider, as Bullet's URDF importer
        # does; triangle-mesh signed contacts are invalid for the open planar
        # board parts. This changes neither vertices nor visual geometry.
        collision_bodies=set(self.board_bodies.values())|set(self.needle_bodies.values())
        for shape,body in enumerate(b.shape_body):
            if body in collision_bodies and b.shape_type[shape]==newton.GeoType.MESH and b.shape_flags[shape]&newton.ShapeFlags.COLLIDE_SHAPES:
                b.shape_type[shape]=newton.GeoType.CONVEX_MESH

    def _sample_goal(self):return contracts.goal(self.object_name)

    def _object_state(self):
        poses=self.robot.state.body_q.numpy()
        body=self.needle_bodies['baseLink'];pose=poses[body]
        position=pose[:3]+Rotation.from_quat(pose[3:]).apply(self.robot.model.body_com.numpy()[body])
        point=poses[self.needle_bodies['waypoint_1']]
        return position,point[:3],bullet_euler(point[3:])

    def _get_obs(self):
        eef=self.robot.link_pose('psm_tool_yaw_link');q=self.robot.measured_joints()
        robot=np.r_[eef[:3],bullet_euler(eef[3:]),-q['psm_tool_gripper1_joint']+q['psm_tool_gripper2_joint']]
        return contracts.observation(robot,self.object_name,*self._object_state(),self.goal)

    def _sample_goal_callback(self):
        _,point,angles=self._object_state()
        self.initial_waypoint_height=float(point[2])
        yaw=bullet_euler(self.robot.link_pose('psm_tool_yaw_link')[3:])[2]
        self._waypoints=contracts.waypoints(self.object_name,point,angles[2],yaw)

    def _action_target(self,eef,action):
        return contracts.action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),action,
            self.workspace_limits1,self.locked_angles)

    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def _is_success(self,a,b):return contracts.is_success(a,b,self.distance_threshold)
    def compute_reward(self,a,b,info=None):return contracts.reward(a,b,self.distance_threshold)

    def step(self,action):
        raise NotImplementedError('MatchBoardRL scene only: contact/attachment runtime is not implemented')

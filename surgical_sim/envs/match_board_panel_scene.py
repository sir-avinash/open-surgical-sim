"""Dev MatchBoardPanelRL scene: articulated three-lid board, table and letter C.

Source inertia, the RL-base PSM, contact materials and convex dispatch follow
MatchBoardScene. The board's three prismatic lids are ordinary Newton joints;
their passive velocity-hold motors belong to the runtime's coupled solve.
"""
import numpy as np
import newton
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from .pick_and_place_scene import PickAndPlaceScene
from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.urdf_assets import link_pose_at_zero
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.tasks import match_board_panel_rl as contracts

# Bullet link index -> URDF link, read from the URDF's joint order.
BOARD_LINKS=[
    'upper_left_0','upper_1','upper_right_2','upper_lid_3','upper_handle_4','upper_bar_5',
    'middle_left_6','middle_7','middle_right_8','middle_lid_9','middle_handle_10','middle_bar_11',
    'lower_left_12','lower_13','lower_right_14','lower_lid_15','lower_handle_16','lower_bar_17']
LID_JOINTS=['upper_lid_joint_3','middle_lid_joint_9','lower_lid_joint_15']


class MatchBoardPanelScene(PickAndPlaceScene):
    # The source RL base imports robots.psm, not psm_RL.
    ROBOT_URDF='psm/psm.urdf'
    CONTACT_PROFILE=MatchBoardContactProfile()
    WORKSPACE_LIMITS1=contracts.WORKSPACE_LIMITS1
    BOARD_URDF='match_board_panel_rl/match_board.urdf'

    def __init__(self,seed=None,controller_factory=None):
        from gymnasium import spaces
        PsmEnv.__init__(self,seed=seed,controller_factory=controller_factory)
        self.observation_space=spaces.Dict({
            'observation':spaces.Box(-np.inf,np.inf,shape=(31,),dtype=np.float64),
            'achieved_goal':spaces.Box(-np.inf,np.inf,shape=(6,),dtype=np.float64),
            'desired_goal':spaces.Box(-np.inf,np.inf,shape=(6,),dtype=np.float64)})
        # PsmEnv's constructor threshold (0.005 * SCALING); the task never replaces it.
        self.distance_threshold=contracts.threshold(self.SCALING)

    def _initial_position(self):
        w=self.workspace_limits1
        return [w[0,0],w[1].mean(),w[2,1]]

    def _scene(self,b):
        self.plane_bodies=self._add_asset(b,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self.table_bodies=self._add_asset(b,'table/table.urdf',np.array([.5,0,.001])*5)
        self.goal_bodies=self._add_asset(b,'sphere/sphere.urdf',[0,0,0])
        start=b.body_count;first_joint=b.joint_count
        self.board_bodies=self._add_asset(b,self.BOARD_URDF,np.array(contracts.POSE_BOARD[0])*5,
            Rotation.from_euler('xyz',contracts.POSE_BOARD[1]).as_quat(),scale=contracts.BOARD_SCALE)
        self._rename(b,start,first_joint,'board')
        self.board_links=[self.board_bodies[name] for name in BOARD_LINKS]
        root=np.eye(4);root[:3,:3]=Rotation.from_euler('xyz',contracts.POSE_BOARD[1]).as_matrix()
        root[:3,3]=np.array(contracts.POSE_BOARD[0])*5
        spawn=link_pose_at_zero(asset_path(self.BOARD_URDF,self.ASSET_SOURCE),BOARD_LINKS[contracts.SPAWN_LINK],
            root_pose=root,scale=contracts.BOARD_SCALE)
        layout=contracts.sample_layout(self.rng,spawn[:3,3],scale=self.SCALING)
        self.object_name=layout['object'];self.target_row=layout['target_row'];self.target_col=layout['target_col']
        self.object_spawn=layout
        start=b.body_count;first_joint=b.joint_count
        self.needle_bodies=self._add_asset(b,layout['urdf'],layout['position'],
            Rotation.from_euler('xyz',layout['euler']).as_quat(),True,scale=layout['scale'])
        self._rename(b,start,first_joint,'object')
        # Bullet's URDF importer treats each authored collision component as a
        # convex hull; keep vertices and visuals unchanged.
        collision_bodies=set(self.board_bodies.values())|set(self.needle_bodies.values())
        for shape,body in enumerate(b.shape_body):
            if body in collision_bodies and b.shape_type[shape]==newton.GeoType.MESH and b.shape_flags[shape]&newton.ShapeFlags.COLLIDE_SHAPES:
                b.shape_type[shape]=newton.GeoType.CONVEX_MESH
        self.lid_joint_names=['board/'+name for name in LID_JOINTS]

    def _link_position(self,link):
        return self.robot.state.body_q.numpy()[self.board_links[link]][:3]

    def _sample_goal(self):
        row,col=self.target_row,self.target_col
        return contracts.goal(self._link_position(row*6+col),self._link_position(row*6+4),scale=self.SCALING)

    def _object_state(self):
        poses=self.robot.state.body_q.numpy()
        body=self.needle_bodies['baseLink'];pose=poses[body]
        position=pose[:3]+Rotation.from_quat(pose[3:]).apply(self.robot.model.body_com.numpy()[body])
        point=poses[self.needle_bodies['waypoint_0']]
        return position,point[:3],bullet_euler(point[3:])

    def _get_obs(self):
        eef=self.robot.link_pose('psm_tool_yaw_link');q=self.robot.measured_joints()
        robot=np.r_[eef[:3],bullet_euler(eef[3:]),-q['psm_tool_gripper1_joint']+q['psm_tool_gripper2_joint']]
        position,point,angles=self._object_state()
        row=self.target_row
        return contracts.observation(robot,position,point,angles,self._link_position(row*6+3),
            self._link_position(row*6+4),self.goal)

    def _sample_goal_callback(self):
        # Source `_block_size` is measured between board links 1 and 0 at reset.
        self._block_size=float(self._link_position(1)[1]-self._link_position(0)[1])
        _,point,angles=self._object_state()
        yaw=bullet_euler(self.robot.link_pose('psm_tool_yaw_link')[3:])[2]
        row=self.target_row
        plan=contracts.waypoints(self._link_position(row*6+4),point,angles[2],yaw,self.goal[:3],
            self._block_size,self.rng,scale=self.SCALING)
        self._waypoints=plan['waypoints'];self._waypoints_done=[False]*len(self._waypoints)
        self.subgoals=plan['subgoals'];self.pos_handle_target=plan['pos_handle_target'];self.pull_noise=plan['pull_noise']

    def _action_target(self,eef,action):
        return contracts.action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),action,
            self.workspace_limits1,self.locked_angles,scale=self.SCALING)

    def get_oracle_action(self,obs):
        return contracts.oracle_action(obs,self._waypoints,self._waypoints_done,scale=self.SCALING)

    def _is_success(self,a,b):return contracts.is_success(a,b,self.distance_threshold)
    def compute_reward(self,a,b,info=None):return contracts.reward(a,b,self.distance_threshold)

    def step(self,action):
        raise NotImplementedError('MatchBoardPanelRL scene only: the physical runtime is a separate class')

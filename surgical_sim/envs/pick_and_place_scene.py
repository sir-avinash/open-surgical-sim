"""Experimental Dev PickAndPlaceRL scene; dual-object attachment is pending.

Not a registered environment. step() intentionally fails until source contact
semantics are implemented. Direct motor dispatch and rigid stepping are usable
for scene diagnostics, not evidence of completed pick-and-place task parity.
"""
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from surgical_sim.tasks import pick_and_place_rl as contracts


class PickAndPlaceScene(PsmEnv):
    ASSET_SOURCE='dev'
    ROBOT_URDF='psm/psm_RL.urdf'
    RESET_SETTLE_STEPS=0
    has_object=True
    block_gripper=False
    lock_yaw=False
    max_episode_steps=100

    def __init__(self,seed=None,controller_factory=None):
        from gymnasium import spaces
        super().__init__(seed=seed,controller_factory=controller_factory)
        self.observation_space=spaces.Dict({
            'observation':spaces.Box(-np.inf,np.inf,shape=(31,),dtype=np.float64),
            'achieved_goal':spaces.Box(-np.inf,np.inf,shape=(6,),dtype=np.float64),
            'desired_goal':spaces.Box(-np.inf,np.inf,shape=(6,),dtype=np.float64)})

    def _initial_position(self):
        w=self.workspace_limits1
        return [w[0,0],w[1,1],w[2].mean()]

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
        self.pot_bodies=[]
        for i,pos in enumerate(contracts.fixed_goal().reshape(2,3)):
            start=b.body_count;first_joint=b.joint_count
            bodies=self._add_asset(b,'pot/pot.urdf',pos,Rotation.from_euler('x',1.57).as_quat(),scale=1.)
            self._rename(b,start,first_joint,f'pot{i}')
            self.pot_bodies.append(bodies)
            if i:self._green(b,bodies['baseLink'])
        w=self.workspace_limits1
        # Preserve source rejection sampling and RNG order: four positions,
        # repeated until separated, then one yaw for each object.
        for attempt in range(100000):
            xy=(self.rng.rand(4)-.5)*.1+np.tile(w[:2].mean(axis=1),2)
            if np.linalg.norm(xy[:2]-xy[2:])>=.1:break
        else:raise RuntimeError('Source object rejection sampling did not converge')
        self.object_bodies=[];self.object_spawn_poses=[]
        for i in range(2):
            yaw=(self.rng.rand()-.5)*np.pi
            pos=np.r_[xy[i*2:i*2+2],w[2,0]+.01]
            quat=Rotation.from_euler('z',yaw).as_quat()
            start=b.body_count;first_joint=b.joint_count
            bodies=self._add_asset(b,'CH4/CH4_waypoints_rl.urdf',pos,quat,True)
            self._rename(b,start,first_joint,f'object{i}')
            self.object_bodies.append(bodies);self.object_spawn_poses.append(np.r_[pos,quat])
            if i:self._green(b,bodies['baseLink'])
        self.needle_bodies=self.object_bodies[0]

    @staticmethod
    def _rename(b,body_start,joint_start,prefix):
        for i in range(body_start,b.body_count):b.body_label[i]=prefix+'/'+b.body_label[i].split('/')[-1]
        for i in range(joint_start,b.joint_count):b.joint_label[i]=prefix+'/'+b.joint_label[i].split('/')[-1]

    @staticmethod
    def _green(b,body):
        for i,parent in enumerate(b.shape_body):
            if parent==body and b.shape_flags[i]&newton.ShapeFlags.VISIBLE:b.shape_color[i]=wp.vec3(0,1,0)

    def _sample_goal(self):return contracts.fixed_goal()

    def _object_state(self):
        poses=self.robot.state.body_q.numpy();objects=[];points=[];angles=[]
        for bodies in self.object_bodies:
            body=bodies['baseLink'];pose=poses[body]
            objects.append(pose[:3]+Rotation.from_quat(pose[3:]).apply(self.robot.model.body_com.numpy()[body]))
            point=poses[bodies['waypoint_1']]
            points.append(point[:3]);angles.append(Rotation.from_quat(point[3:]).as_euler('xyz'))
        return np.array(objects),np.array(points),np.array(angles)

    def _get_obs(self):
        eef=self.robot.link_pose('psm_tool_yaw_link');q=self.robot.measured_joints()
        robot=np.r_[eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),-q['psm_tool_gripper1_joint']+q['psm_tool_gripper2_joint']]
        return contracts.observation(robot,*self._object_state(),self.goal)

    def _sample_goal_callback(self):
        _,points,angles=self._object_state()
        yaw=Rotation.from_quat(self.robot.link_pose('psm_tool_yaw_link')[3:]).as_euler('xyz')[2]
        self._waypoints=contracts.waypoints(points,angles[:,2],yaw,self.goal)

    def _action_target(self,eef,action):
        return contracts.action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),action,
            self.workspace_limits1,self.locked_angles)

    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def _is_success(self,a,b):return contracts.is_success(a,b)
    def compute_reward(self,a,b,info=None):return contracts.reward(a,b)

    def step(self,action):
        raise NotImplementedError('PickAndPlaceRL dual-object contact/attachment runtime is not implemented')

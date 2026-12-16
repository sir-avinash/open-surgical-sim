"""Experimental, unregistered original NeedleRings goal-task runtime.

The pinned source publishes no Gym ID or horizon. max_episode_steps is an
explicit port rollout budget (default 100), not a claimed source registration.
Separate variants implement matrix and injected-device controls; hardware I/O
and force feedback remain outside this runtime.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .needle_rings_scene import NeedleRingsScene
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.tasks.peg_board_attachment import PegBoardAttachment
from surgical_sim.tasks.peg_board_bimanual_rl import observation
from surgical_sim.tasks import needle_rings as contracts
from surgical_sim.tasks.contracts import success,sparse_reward


class NeedleRingsAttachment(PegBoardAttachment):
    MAX_FORCE=20.
    def _height_requirement(self,height,goal_height):
        # Original NeedleRings._meet_contact_constraint_requirement returns True.
        return True


class NeedleRings(NeedleRingsScene):
    ATTACHMENT_CLASS=NeedleRingsAttachment
    def __init__(self,seed=None,*,max_episode_steps=100):
        from gymnasium import spaces
        if not isinstance(max_episode_steps,int) or max_episode_steps<1:raise ValueError('Expected a positive rollout budget')
        self.max_episode_steps=max_episode_steps;self.attachment=None;self.elapsed_steps=0
        self.action_space=spaces.Box(-1.,1.,(10,),dtype=np.float32)
        self.observation_space=spaces.Dict({name:spaces.Box(-np.inf,np.inf,(size,),dtype=np.float64)
            for name,size in [('observation',35),('achieved_goal',3),('desired_goal',3)]})
        self.reset(seed=seed)

    def _marker_position(self):return np.array([2.7,0,3.405],dtype=np.float32).astype(float)

    def reset(self,seed=None):
        if self.attachment is not None:self.attachment.close()
        super().__init__()
        for _ in range(60):self.robot.step()
        self.goal=self._marker_position()
        self.attachment=self.ATTACHMENT_CLASS(self._attach,self._collision_filter,[13],13)
        self.elapsed_steps=0
        transforms=[]
        for kin in self.kinematics:
            frames=kin.forward({});offset=np.linalg.inv(frames['psm_tool_tip_link'])@frames['psm_tool_yaw_link']
            def convert(pose,offset=offset):
                world=np.eye(4);world[:3,3]=pose[0];world[:3,:3]=Rotation.from_quat(pose[1]).as_matrix()
                result=world@offset
                return result[:3,3],Rotation.from_matrix(result[:3,:3]).as_quat()
            transforms.append(convert)
        self._waypoints=contracts.waypoints(self._needle_pose('waypoint_5')[:3],self._needle_pose('waypoint_4')[:3],self.goal,transforms)
        return self._get_obs()

    def _needle_pose(self,name='baseLink'):
        return self.robot.state.body_q.numpy()[self.source_bodies[13][name]].astype(float)

    def _get_obs(self):
        q=self.robot.measured_joints();state=[]
        for prefix in ('psm','psm2'):
            pose=self.robot.link_pose(prefix+'_tool_yaw_link')
            state.extend(np.r_[pose[:3],bullet_euler(pose[3:]),-q[prefix+'_tool_gripper1_joint']+q[prefix+'_tool_gripper2_joint']])
        points=[self._needle_pose(name) for name in ('waypoint_4','waypoint_5')]
        return observation(state,self._needle_pose()[:3],[p[:3] for p in points],[bullet_euler(p[3:]) for p in points],self.goal)

    def object_contacts(self,arm):
        prefix=('psm','psm2')[arm]
        jaws=[self.robot.bodies[prefix+f'_tool_gripper{i}_link'] for i in (1,2)]
        touching=self.robot.motor_controller.touching_bodies(jaws,self.source_bodies[13].values(),max_distance=None)
        return [[13] if hit else [] for hit in touching]

    def _attach(self,arm,frame_object,child_object,force):
        parent=self.robot.bodies[('psm','psm2')[arm]+'_tool_yaw_link']
        return WarpBoundedWeld(self.robot,parent,self.source_bodies[child_object]['baseLink'],max_force=force)

    def _collision_filter(self,*args):raise NotImplementedError('Approximate-contact mode is not implemented')

    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def compute_reward(self,achieved,desired,info=None):return sparse_reward(achieved,desired)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected finite action (10,)')
        action=np.clip(action,-1,1);self.command_action(action)
        return self._finish_step([action[4],action[9]])

    def _finish_step(self,grips):
        for arm in (0,1):self.attachment.command(arm,grips[arm],self.object_contacts(arm))
        for _ in range(48):self.robot.step()
        arm=self.attachment.activated
        contacts=self.object_contacts(arm) if arm>=0 else [[],[]]
        self.attachment.update(0.,0.,contacts)
        self.elapsed_steps+=1;obs=self._get_obs();done=self.elapsed_steps>=self.max_episode_steps
        return obs,self.compute_reward(obs['achieved_goal'],self.goal),done,{
            'is_success':success(obs['achieved_goal'],self.goal),'TimeLimit.truncated':done,
            'backend':'newton','horizon_source':'port rollout budget'}

    def close(self):
        if self.attachment is not None:self.attachment.close()
        super().close()

"""Experimental original single-arm Peg Board goal-task runtimes."""
import numpy as np
from .peg_board_org_scene import PegBoardOrgScene
from .pick_place_org import PickAndPlace
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.tasks import peg_board_org as contracts
from surgical_sim.tasks.peg_board_org_attachment import PegBoardOrgAttachment


class PegBoard(PegBoardOrgScene):
    VARIANT='original'
    _attach=PickAndPlace._attach
    object_contacts=PickAndPlace.object_contacts
    _collision_filter=PickAndPlace._collision_filter

    def __init__(self,*,target_index,max_episode_steps=100):
        from gymnasium import spaces
        if not isinstance(max_episode_steps,int) or max_episode_steps<1:raise ValueError('Expected positive rollout budget')
        contracts.layout(variant=self.VARIANT,target_index=target_index)
        self.target_index=target_index;self.max_episode_steps=max_episode_steps
        self.attachment=None;self.robot=None;self.block_gripper=False;self.elapsed_steps=0
        self.action_space=spaces.Box(-1.,1.,(5,),dtype=np.float32)
        self.observation_space=spaces.Dict({key:spaces.Box(-np.inf,np.inf,(size,),dtype=np.float64)
            for key,size in [('observation',19),('achieved_goal',3),('desired_goal',3)]})
        self.reset()

    def _marker_position(self):return contracts.goal(variant=self.VARIANT)

    def reset(self):
        self.close()
        PegBoardOrgScene.__init__(self,target_index=self.target_index,variant=self.VARIANT)
        for _ in range(60):self.robot.step()
        self.goal=contracts.goal(variant=self.VARIANT);self.elapsed_steps=0;self.attachment_history=[]
        self.attachment=PegBoardOrgAttachment(self._attach,self._collision_filter,self.rigid_ids,9,variant=self.VARIANT)
        obj=self._object_pose();eef=self.robot.link_pose('psm_tool_yaw_link');peg=self._object_pose(self.layout['target_id'])
        self._waypoints=contracts.waypoints(obj[:3],bullet_euler(obj[3:])[2],bullet_euler(eef[3:])[2],peg[:3],variant=self.VARIANT)
        return self._get_obs()

    def _object_pose(self,source_id=9):
        return self.robot.state.body_q.numpy()[self.source_bodies[source_id]['baseLink']].astype(float)

    def _get_obs(self):
        eef=self.robot.link_pose('psm_tool_yaw_link');q=self.robot.measured_joints();obj=self._object_pose()
        robot=np.r_[eef[:3],bullet_euler(eef[3:]),-q['psm_tool_gripper1_joint']+q['psm_tool_gripper2_joint']]
        return contracts.observation(robot,obj[:3],bullet_euler(obj[3:]),self.goal)

    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def compute_reward(self,achieved,desired,info=None):return contracts.reward(achieved,desired)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.ndim>1:action=action.squeeze(axis=-1)
        if action.shape!=(5,) or not np.isfinite(action).all():raise ValueError('Expected finite five-value yaw/jaw action')
        action=np.clip(action,-1,1)
        self.command_action(action,block_gripper=self.block_gripper)
        self.attachment.command(0,action[4],self.object_contacts(),blocked=self.block_gripper)
        for _ in range(48):self.robot.step()
        self.attachment.update(self._object_pose()[2],self.goal[2],self.object_contacts(),blocked=self.block_gripper)
        self.elapsed_steps+=1;obs=self._get_obs();done=self.elapsed_steps>=self.max_episode_steps
        return obs,self.compute_reward(obs['achieved_goal'],self.goal),done,{
            'is_success':contracts.is_success(obs['achieved_goal'],self.goal),'TimeLimit.truncated':done,
            'backend':'newton','horizon_source':'port rollout budget'}

    def close(self):
        if self.attachment is not None:self.attachment.close();self.attachment=None
        for weld in getattr(self,'attachment_history',[]):weld.release()
        self.attachment_history=[]
        super().close()


class PegBoardHaptic(PegBoard):
    VARIANT='haptic'

    def __init__(self,reader,*,target_index,max_episode_steps=100):
        if not callable(reader):raise TypeError('Expected an injected right-hand sample reader')
        self.reader=reader
        super().__init__(target_index=target_index,max_episode_steps=max_episode_steps)

    def get_oracle_action(self,obs=None):
        sample=np.zeros(5,dtype=np.float32);self.reader(sample)
        return contracts.haptic_action(sample)

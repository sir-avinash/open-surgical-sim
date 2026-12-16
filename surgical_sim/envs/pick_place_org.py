"""Experimental original Pick and Place tasks with five-value yaw actions."""
import numpy as np
from .pick_place_org_scene import PickPlaceOrgScene
from .pick_place_full import PickAndPlaceFullDof
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.tasks import pick_place_org as contracts
from surgical_sim.tasks.pick_place_org_attachment import PickPlaceOrgAttachment
from surgical_sim.tasks.contracts import success,sparse_reward


class PickAndPlace(PickPlaceOrgScene):
    VARIANT='original'
    _object_pose=PickAndPlaceFullDof._object_pose
    _get_obs=PickAndPlaceFullDof._get_obs
    object_contacts=PickAndPlaceFullDof.object_contacts
    _collision_filter=PickAndPlaceFullDof._collision_filter

    def __init__(self,seed=None,*,max_episode_steps=100):
        from gymnasium import spaces
        if not isinstance(max_episode_steps,int) or max_episode_steps<1:raise ValueError('Expected positive rollout budget')
        self.max_episode_steps=max_episode_steps;self.attachment=None;self.robot=None;self.rng=np.random.RandomState(seed)
        self.block_gripper=False;self.elapsed_steps=0
        self.action_space=spaces.Box(-1.,1.,(5,),dtype=np.float32)
        self.observation_space=spaces.Dict({key:spaces.Box(-np.inf,np.inf,(size,),dtype=np.float64)
            for key,size in [('observation',19),('achieved_goal',3),('desired_goal',3)]})
        self.reset(seed=seed)

    def _marker_position(self):
        clone=np.random.RandomState();clone.set_state(self.rng.get_state())
        return contracts.sample_goal(clone)

    def reset(self,seed=None):
        self.close()
        if seed is not None:self.rng=np.random.RandomState(seed)
        PickPlaceOrgScene.__init__(self,variant=self.VARIANT,rng=self.rng)
        for _ in range(60):self.robot.step()
        self.goal=contracts.sample_goal(self.rng);self.elapsed_steps=0;self.attachment_history=[]
        self.attachment=PickPlaceOrgAttachment(self._attach,self._collision_filter,self.rigid_ids,8)
        point=self._object_pose('waypoint_1');eef=self.robot.link_pose('psm_tool_yaw_link')
        self._waypoints=contracts.waypoints(point[:3],bullet_euler(point[3:])[2],bullet_euler(eef[3:])[2],self.goal)
        return self._get_obs()

    def _attach(self,arm,frame_object,child_object,force):
        if arm!=0 or frame_object!=child_object:raise ValueError('Original single-arm attachment requires the contacted frame and child')
        weld=WarpBoundedWeld(self.robot,self.robot.bodies['psm_tool_yaw_link'],self.source_bodies[child_object]['baseLink'],max_force=force)
        self.attachment_history.append(weld)
        return weld

    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def compute_reward(self,achieved,desired,info=None):return sparse_reward(achieved,desired)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.ndim>1:action=action.squeeze(axis=-1)
        if action.shape!=(5,) or not np.isfinite(action).all():raise ValueError('Expected finite five-value yaw/jaw action')
        action=np.clip(action,-1,1)
        self.command_action(action,block_gripper=self.block_gripper)
        self.attachment.command(0,action[4],self.object_contacts(),blocked=self.block_gripper)
        for _ in range(48):self.robot.step()
        self.attachment.update(0.,0.,self.object_contacts(),blocked=self.block_gripper)
        self.elapsed_steps+=1;obs=self._get_obs();done=self.elapsed_steps>=self.max_episode_steps
        return obs,self.compute_reward(obs['achieved_goal'],self.goal),done,{
            'is_success':success(obs['achieved_goal'],self.goal),'TimeLimit.truncated':done,
            'backend':'newton','horizon_source':'port rollout budget'}

    def close(self):
        if self.attachment is not None:self.attachment.close();self.attachment=None
        for weld in getattr(self,'attachment_history',[]):weld.release()
        self.attachment_history=[]
        super().close()


class PickAndPlaceHaptic(PickAndPlace):
    VARIANT='haptic'

    def __init__(self,reader,seed=None,*,max_episode_steps=100):
        if not callable(reader):raise TypeError('Expected an injected right-hand sample reader')
        self.reader=reader
        super().__init__(seed,max_episode_steps=max_episode_steps)

    def get_oracle_action(self,obs=None):
        sample=np.zeros(5,dtype=np.float32);self.reader(sample)
        return contracts.haptic_action(sample)

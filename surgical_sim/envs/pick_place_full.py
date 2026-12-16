"""Experimental unregistered matrix-step Pick and Place variants.

No hardware connection or implicit conversion from the incompatible source
five-value haptic/oracle vector to a four-value matrix command.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .pick_place_full_scene import PickPlaceFullScene
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.tasks import pick_place_full as contracts
from surgical_sim.tasks.pick_place_full_attachment import PickPlaceFullAttachment
from surgical_sim.tasks.contracts import success,sparse_reward


class PickAndPlaceFullDof(PickPlaceFullScene):
    VARIANT='full-dof'

    def __init__(self,seed=None,*,max_episode_steps=100):
        from gymnasium import spaces
        if not isinstance(max_episode_steps,int) or max_episode_steps<1:raise ValueError('Expected positive rollout budget')
        self.max_episode_steps=max_episode_steps;self.attachment=None;self.robot=None;self.rng=np.random.RandomState(seed)
        self.block_gripper=False;self.elapsed_steps=0
        self.observation_space=spaces.Dict({key:spaces.Box(-np.inf,np.inf,(size,),dtype=np.float64)
            for key,size in [('observation',19),('achieved_goal',3),('desired_goal',3)]})
        self.reset(seed=seed)

    def _marker_position(self):
        clone=np.random.RandomState();clone.set_state(self.rng.get_state())
        return contracts.sample_goal(clone)

    def reset(self,seed=None):
        self.close()
        if seed is not None:self.rng=np.random.RandomState(seed)
        PickPlaceFullScene.__init__(self,variant=self.VARIANT,rng=self.rng)
        for _ in range(60):self.robot.step()
        self.goal=contracts.sample_goal(self.rng);self.elapsed_steps=0
        self.attachment=PickPlaceFullAttachment(self._attach,self._collision_filter,self.rigid_ids,8)
        self.attachment_history=[]
        point=self._object_pose('waypoint_1');eef=self.robot.link_pose('psm_tool_yaw_link')
        self._waypoints=contracts.waypoints(point[:3],bullet_euler(point[3:])[2],bullet_euler(eef[3:])[2],self.goal)
        return self._get_obs()

    def _object_pose(self,name='baseLink',source_id=8):
        return self.robot.state.body_q.numpy()[self.source_bodies[source_id][name]].astype(float)

    def _get_obs(self):
        eef=self.robot.link_pose('psm_tool_yaw_link');q=self.robot.measured_joints()
        robot=np.r_[eef[:3],bullet_euler(eef[3:]),-q['psm_tool_gripper1_joint']+q['psm_tool_gripper2_joint']]
        point=self._object_pose('waypoint_1')
        return contracts.observation(robot,self._object_pose()[:3],point[:3],bullet_euler(point[3:]),self.goal)

    def object_contacts(self):
        jaws=[self.robot.bodies[f'psm_tool_gripper{i}_link'] for i in (1,2)]
        contacts=[[],[]]
        for source_id in self.rigid_ids:
            hits=self.robot.motor_controller.touching_bodies(jaws,self.source_bodies[source_id].values(),max_distance=None)
            for index,hit in enumerate(hits):
                if hit:contacts[index].append(source_id)
        return contacts

    def _attach(self,arm,frame_object,child_object,force):
        parent=self.robot.bodies['psm_tool_yaw_link'];child=self.source_bodies[child_object]['baseLink']
        weld=WarpBoundedWeld(self.robot,parent,child,max_force=force)
        if frame_object!=child_object:
            mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
            frame=self.source_bodies[frame_object]['baseLink'];native=int(np.flatnonzero(mapping==frame)[0])
            rotation=Rotation.from_matrix(weld.data.xmat[weld.native_parent].reshape(3,3))
            weld.offset=rotation.inv().apply(weld.data.xipos[native]-weld.data.xipos[weld.native_parent])
            weld.relative_rotation=rotation.inv()*Rotation.from_matrix(weld.data.xmat[native].reshape(3,3))
        self.attachment_history.append(weld)
        return weld

    def _collision_filter(self,*args):raise NotImplementedError('Approximate-contact mode is not implemented')
    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def compute_reward(self,achieved,desired,info=None):return sparse_reward(achieved,desired)

    def step_matrix(self,action,orientation):
        self.command_full_dof(action,orientation,block_gripper=self.block_gripper)
        self.attachment.command(0,action[3],self.object_contacts(),blocked=self.block_gripper)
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


class PickAndPlaceHaptic(PickAndPlaceFullDof):
    VARIANT='haptic'

    def __init__(self,reader,seed=None,*,max_episode_steps=100):
        if not callable(reader):raise TypeError('Expected an injected right-hand sample reader')
        self.reader=reader
        super().__init__(seed,max_episode_steps=max_episode_steps)

    def get_oracle_action(self,obs=None):
        sample=np.zeros(5,dtype=np.float32);self.reader(sample)
        return contracts.haptic_action(sample)

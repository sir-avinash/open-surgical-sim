"""Experimental unregistered BiPegBoardFullDof with explicit matrix inputs."""
import numpy as np
from scipy.spatial.transform import Rotation
from .peg_board_full_scene import PegBoardFullScene
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.tasks import peg_board_full as contracts
from surgical_sim.tasks.pick_place_full_attachment import PickPlaceFullAttachment


class BiPegBoardFullDof(PegBoardFullScene):
    def __init__(self,*,target_index,max_episode_steps=100):
        from gymnasium import spaces
        if not isinstance(max_episode_steps,int) or max_episode_steps<1:raise ValueError('Expected positive rollout budget')
        contracts.layout(target_index=target_index)
        self.target_index=target_index;self.max_episode_steps=max_episode_steps
        self.attachment=None;self.robot=None;self.elapsed_steps=0
        self.observation_space=spaces.Dict({key:spaces.Box(-np.inf,np.inf,(size,),dtype=np.float64)
            for key,size in [('observation',35),('achieved_goal',3),('desired_goal',3)]})
        self.reset()

    def _marker_position(self):return contracts.goal()

    def reset(self):
        self.close()
        PegBoardFullScene.__init__(self,target_index=self.target_index)
        for _ in range(60):self.robot.step()
        self.goal=contracts.goal();self.elapsed_steps=0;self.attachment_history=[]
        # PsmsEnv inherits PsmEnv's selected-frame/contacted-child callback.
        self.attachment=PickPlaceFullAttachment(self._attach,self._collision_filter,self.rigid_ids,10)
        point=self._object_pose('waypoint_1');eef=self.robot.link_pose('psm_tool_yaw_link')
        peg=self._object_pose(source_id=self.layout['target_id'])
        self._waypoints=contracts.waypoints(point[:3],bullet_euler(point[3:])[2],bullet_euler(eef[3:])[2],peg[:3])
        return self._get_obs()

    def _object_pose(self,name='baseLink',source_id=10):
        return self.robot.state.body_q.numpy()[self.source_bodies[source_id][name]].astype(float)

    def _get_obs(self):
        joints=self.robot.measured_joints();state=[]
        for prefix in ('psm','psm2'):
            pose=self.robot.link_pose(prefix+'_tool_yaw_link')
            state.extend(np.r_[pose[:3],bullet_euler(pose[3:]),-joints[prefix+'_tool_gripper1_joint']+joints[prefix+'_tool_gripper2_joint']])
        points=[self._object_pose(name) for name in ('waypoint_1','waypoint_2')]
        return contracts.observation(state,self._object_pose()[:3],[p[:3] for p in points],
            [bullet_euler(p[3:]) for p in points],self.goal)

    def object_contacts(self,arm):
        prefix=('psm','psm2')[arm]
        jaws=[self.robot.bodies[prefix+f'_tool_gripper{i}_link'] for i in (1,2)];contacts=[[],[]]
        for source_id in self.rigid_ids:
            hits=self.robot.motor_controller.touching_bodies(jaws,self.source_bodies[source_id].values(),max_distance=None)
            for index,hit in enumerate(hits):
                if hit:contacts[index].append(source_id)
        return contacts

    def _attach(self,arm,frame_object,child_object,force):
        parent=self.robot.bodies[('psm','psm2')[arm]+'_tool_yaw_link']
        weld=WarpBoundedWeld(self.robot,parent,self.source_bodies[child_object]['baseLink'],max_force=force)
        if frame_object!=child_object:
            mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
            native=int(np.flatnonzero(mapping==self.source_bodies[frame_object]['baseLink'])[0])
            rotation=Rotation.from_matrix(weld.data.xmat[weld.native_parent].reshape(3,3))
            weld.offset=rotation.inv().apply(weld.data.xipos[native]-weld.data.xipos[weld.native_parent])
            weld.relative_rotation=rotation.inv()*Rotation.from_matrix(weld.data.xmat[native].reshape(3,3))
        self.attachment_history.append(weld)
        return weld

    def _collision_filter(self,*args):raise NotImplementedError('Approximate-contact mode is not implemented')
    def get_oracle_action(self,obs):return contracts.oracle_action(obs,self._waypoints)
    def compute_reward(self,achieved,desired,info=None):return contracts.reward(achieved,desired)

    def current_rcm_pose(self,arm):
        if arm not in (0,1):raise ValueError('Expected arm 0 or 1')
        pose=self.robot.link_pose(('psm','psm2')[arm]+'_tool_yaw_link')
        world=np.eye(4);world[:3,3]=pose[:3];world[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix()
        tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
        rcm=self.kinematics[arm].forward({})['psm_remote_center_link']
        local=np.linalg.inv(rcm)@world@tool;local[:3,3]/=self.SCALING
        return local

    def step_matrix(self,right_action,right_orientation,left_action,left_orientation):
        self.command_full_dof(right_action,right_orientation,left_action,left_orientation)
        for arm,action in enumerate((right_action,left_action)):
            self.attachment.command(arm,action[3],self.object_contacts(arm))
        for _ in range(48):self.robot.step()
        arm=self.attachment.activated
        self.attachment.update(0.,0.,self.object_contacts(arm) if arm>=0 else [[],[]])
        self.elapsed_steps+=1;obs=self._get_obs();done=self.elapsed_steps>=self.max_episode_steps
        return obs,self.compute_reward(obs['achieved_goal'],self.goal),done,{
            'is_success':contracts.is_success(obs['achieved_goal'],self.goal),'TimeLimit.truncated':done,
            'backend':'newton','horizon_source':'port rollout budget'}

    def close(self):
        if self.attachment is not None:self.attachment.close();self.attachment=None
        for weld in getattr(self,'attachment_history',[]):weld.release()
        self.attachment_history=[]
        super().close()

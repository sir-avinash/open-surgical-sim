"""Experimental source BiPegTransfer; shared two-arm physics and single-owner grasp."""
import numpy as np
from scipy.spatial.transform import Rotation
from .peg_transfer import PegTransfer,source_block_contacts
from .needle_pick import wrap
from surgical_sim.robots.psm_pair import PsmPair
from surgical_sim.backends.bounded_weld import BoundedWeld


class BiPegTransfer(PegTransfer):
    NUM_BLOCKS=6
    WAYPOINT_NAMES=('waypoint_1','waypoint_2')
    RESET_SETTLE_STEPS=60

    def __init__(self,seed=None,controller_factory=source_block_contacts):
        from gymnasium import spaces
        self.controller_factory=controller_factory
        self.rng=np.random.RandomState(seed)
        self.action_space=spaces.Box(-1.,1.,shape=(10,),dtype=np.float32)
        self.observation_space=spaces.Dict({
            'observation':spaces.Box(-np.inf,np.inf,shape=(35,),dtype=np.float64),
            'achieved_goal':spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64),
            'desired_goal':spaces.Box(-np.inf,np.inf,shape=(3,),dtype=np.float64)})
        self.reset()

    def _configure_scene(self,b):pass

    def _make_pair(self):
        return PsmPair(scale=self.SCALING,scene_builder=self._scene,
            workspace_limits=[[[.5,.6],[0,.05],[.686,.745]],[[.5,.6],[-.05,0],[.686,.745]]],
            controller_factory=self.controller_factory)

    def reset(self,seed=None):
        if seed is not None:self.rng=np.random.RandomState(seed)
        self.pair=self._make_pair()
        self.robot=self.pair.robot
        for _ in range(self.RESET_SETTLE_STEPS):self.robot.step()
        m=self.robot.solver.mj_model;mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._needle_native=int(np.flatnonzero(mapping==self.needle_bodies['baseLink'])[0])
        self._jaws=[[m.body(f'{prefix}_{prefix}_tool_gripper{j}_link').id for j in (1,2)] for prefix in self.pair.prefixes]
        self._activated=-1;self._contact_constraint=None;self.attachments=[];self.grasp_events=[]
        self.elapsed_steps=0;self.goal=self._sample_goal();self._sample_goal_callback()
        return self._get_obs()

    def _get_obs(self):
        state=self.pair.observation();poses=self.robot.state.body_q.numpy()
        obj=poses[self.needle_bodies['baseLink']]
        center=obj[:3]+Rotation.from_quat(obj[3:]).apply(self.robot.model.body_com.numpy()[self.needle_bodies['baseLink']])
        waypoints=[]
        for name in self.WAYPOINT_NAMES:
            pose=poses[self.needle_bodies[name]]
            waypoints.extend([pose[:3],Rotation.from_quat(pose[3:]).as_euler('xyz')])
        obs=np.concatenate([state,center,center-state[:3],center-state[7:10],*waypoints]).astype(np.float64)
        return {'observation':obs,'achieved_goal':center.astype(np.float64),'desired_goal':self.goal.copy()}

    def jaw_contacts(self,arm):
        m=self.robot.solver.mj_model;touch=set()
        for c in self.robot.solver.mj_data.contact:
            bodies={int(m.geom_bodyid[int(g)]) for g in c.geom}
            if self._needle_native in bodies:touch.update(bodies)
        return [j in touch for j in self._jaws[arm]]

    def _release_arm(self,arm):
        if self._activated!=arm:return
        if self._contact_constraint is not None:self._contact_constraint.release()
        self._contact_constraint=None;self._activated=-1
        self.grasp_events.append({'event':'release','arm':arm,'step':self.elapsed_steps})

    def _set_action(self,action):
        info=self.pair.apply_action(action)
        for arm in range(2):
            if action[arm*5+4]>=0:self._release_arm(arm)
            elif self._activated<0 and all(self.jaw_contacts(arm)):
                self._activated=arm
                self.grasp_events.append({'event':'contact_activation','arm':arm,'step':self.elapsed_steps})
        return info

    def step(self,action):
        action=np.asarray(action,float)
        if action.shape==(10,1):action=action[:,0]
        if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected a finite ten-value action')
        info=self._set_action(np.clip(action,-1.,1.))
        for _ in range(48):self.robot.step()
        self._step_callback()
        self.elapsed_steps+=1;obs=self._get_obs();done=self.elapsed_steps>=self.max_episode_steps
        info.update({'is_success':self._is_success(obs['achieved_goal'],self.goal),'TimeLimit.truncated':done,'backend':'newton'})
        return obs,self.compute_reward(obs['achieved_goal'],self.goal),done,info

    def _step_callback(self):
        if self._activated>=0:
            if self._contact_constraint is None and self._meet_contact_constraint_requirement():
                parent=self.robot.bodies[self.pair.prefixes[self._activated]+'_tool_yaw_link']
                self._contact_constraint=BoundedWeld(self.robot,parent,self.needle_bodies['baseLink'],max_force=20.)
                self.attachments.append(self._contact_constraint)
                self.grasp_events.append({'event':'stabilize','arm':self._activated,'step':self.elapsed_steps})
            elif self._contact_constraint is not None and not any(self.jaw_contacts(self._activated)):
                self._release_arm(self._activated)

    def _sample_goal_callback(self):
        poses=self.robot.state.body_q.numpy();objects=[];yaws=[]
        for arm in range(2):
            obj=poses[self.needle_bodies[f'waypoint_{arm+1}']];objects.append(obj[:3])
            yaw=Rotation.from_quat(obj[3:]).as_euler('xyz')[2]
            eef=Rotation.from_quat(self.robot.link_pose(self.pair.prefixes[arm]+'_tool_yaw_link')[3:]).as_euler('xyz')[2]
            yaws.append(yaw if abs(wrap(yaw-eef))<abs(wrap(yaw+np.pi-eef)) else wrap(yaw+np.pi))
        peg=self.peg_positions[self._pegs[self.target_block+6]];s=self.SCALING
        middle=[np.array([obj[0],obj[1]-peg[1],obj[2]+.043*s]) for obj in objects]
        high1=middle[0]+[0,0,.01*s];high2=middle[1]+[0,0,.01*s]
        approach2=objects[1]+[0,0,.0132*s]
        above2=np.r_[objects[1][:2],middle[1][2]]
        place=np.r_[self.goal[:2]+objects[0][:2]-peg[:2],middle[0][2]]
        pairs=[(high1,.5,above2,.5),(high1,.5,approach2,.5),(high1,.5,approach2,-.5),
               (high1,.5,above2,-.5),(high1,.5,middle[1],-.5),(middle[0],.5,middle[1],-.5),
               (middle[0],-.5,middle[1],-.5),(middle[0],-.5,middle[1],.5),
               (middle[0],-.5,high2,.5),(place,-.5,high2,.5),(place,.5,high2,.5)]
        self._waypoints=[np.r_[p1,yaws[0],j1,p2,yaws[1],j2] for p1,j1,p2,j2 in pairs]
        self._waypoints_done=[False]*11

    def get_oracle_action(self,obs):
        action=np.zeros(10)
        for i,waypoint in enumerate(self._waypoints):
            if self._waypoints_done[i]:continue
            reached=[]
            for arm in range(2):
                a=arm*5;o=arm*7
                delta=(waypoint[a:a+3]-obs['observation'][o:o+3])/.01/self.SCALING
                yaw=np.clip(waypoint[a+3]-obs['observation'][o+5],-1,1)
                if np.abs(delta).max()>1:delta/=np.abs(delta).max()
                delta*=.7;action[a:a+5]=np.r_[delta,yaw,waypoint[a+4]]
                reached.append(np.linalg.norm(delta)*.01/.7<.002 and abs(yaw)<np.deg2rad(2))
            if all(reached):self._waypoints_done[i]=True
            break
        return action

    def close(self):self.robot=None;self.pair=None

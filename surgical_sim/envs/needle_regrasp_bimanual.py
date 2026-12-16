"""Experimental source NeedleRegrasp with physical reset grasp and pitch actions.

Reset preserves source teleports and its temporary world constraint. Runtime
handoffs use contact-gated, force-capped attachments, never body teleportation.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .peg_transfer_bimanual import BiPegTransfer
from surgical_sim.robots.psm_pair import PsmPair
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.backends.world_target import WorldTarget
from surgical_sim.backends.bounded_weld import BoundedWeld
from surgical_sim.tasks.contracts import success


def source_needle_contacts(robot):
    motor=CoupledContactMotor(robot);m=robot.solver.mj_model
    for i in range(m.ngeom):
        if m.body(int(m.geom_bodyid[i])).name=='needle_baseLink' and m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_margin[i]=.001;motor.surface_margins[i]=.001


class NeedleRegrasp(BiPegTransfer):
    NEEDLE_URDF='needle/needle_40mm.urdf'
    RESET_SETTLE_STEPS=0
    WAYPOINT_NAMES=('waypoint_4','waypoint_5')
    WAYPOINT_BODY='waypoint_4'

    def __init__(self,seed=None,max_init_attempts=20,controller_factory=source_needle_contacts):
        if not isinstance(max_init_attempts,int) or max_init_attempts<1:raise ValueError('Expected positive reset attempt limit')
        self.max_init_attempts=max_init_attempts
        super().__init__(seed=seed,controller_factory=controller_factory)

    def _scene(self,b):
        self.table_bodies=self._add_asset(b,'table/table.urdf',np.array([.5,0,.001])*self.SCALING)
        self.needle_bodies=self._add_asset(b,self.NEEDLE_URDF,[.01*self.SCALING,0,0],floating=True)
        self._add_ground(b)

    def _add_ground(self,b):b.add_ground_plane()

    def _make_pair(self):
        return PsmPair(scale=self.SCALING,mode='pitch',scene_builder=self._scene,
            workspace_limits=[[[.55,.6],[.01,.08],[.695,.745]],[[.55,.6],[-.08,-.01],[.695,.745]]],
            controller_factory=self.controller_factory)

    def reset(self,seed=None):
        if seed is not None:self.rng=np.random.RandomState(seed)
        self.pair=self._make_pair()
        self.robot=self.pair.robot
        self.pair.reset_positions(self.pair.workspace.mean(axis=2),Rotation.from_euler('xyz',[0,-90,-90],degrees=True).as_quat())
        self.workspace_limits1,self.workspace_limits2=self.pair.workspace
        model=self.robot.solver.mj_model;mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._needle_native=int(np.flatnonzero(mapping==self.needle_bodies['baseLink'])[0])
        self._jaws=[[model.body(f'{prefix}_{prefix}_tool_gripper{j}_link').id for j in (1,2)] for prefix in self.pair.prefixes]
        self._activated=-1;self._contact_constraint=None;self.attachments=[];self.grasp_events=[];self.elapsed_steps=0
        self.reset_attempts=[]
        w=self.workspace_limits1;span=(w[:,1]-w[:,0])/3
        for attempt in range(self.max_init_attempts):
            self._release_arm(0)
            self.robot.command({'psm_tool_gripper1_joint':-np.deg2rad(40)})  # source reset opens 80 degrees
            self._settle(120)
            pos=self.rng.uniform(w[:,0]+span,w[:,1]-span)
            pitch=self.rng.uniform(-105.,-75.)
            quat=Rotation.from_euler('xyz',[-90,pitch,90],degrees=True).as_quat()
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'],pos,quat)
            waypoint=self.robot.state.body_q.numpy()[self.needle_bodies['waypoint_5']].copy()
            angles=Rotation.from_quat(waypoint[3:]).as_euler('xyz',degrees=True)
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'],[0,0,.01*self.SCALING],[0,0,0,1])
            tip_quat=Rotation.from_euler('xyz',[90,-90-angles[1],90],degrees=True).as_quat()
            target=self.pair.eef_from_tip(waypoint[:3]+[.0015*self.SCALING,0,0],tip_quat)
            measured=self.robot.measured_joints()
            ik=self.pair.kinematics[0].inverse('psm_tool_yaw_link',target,self.pair.active,[measured[n] for n in self.pair.active])
            record={'attempt':attempt+1,'position':pos.tolist(),'pitch_deg':pitch,'ik_success':bool(ik['success'])}
            self.reset_attempts.append(record)
            if not ik['success']:continue
            self.robot.command(ik['positions']);self._settle(240)
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'],pos,quat)
            fixed=WorldTarget(self.robot,self.robot.bodies['psm_base_link'],self.needle_bodies['baseLink'],pos)
            fixed.set_target(pos,quat)
            self.robot.command({'psm_tool_gripper1_joint':0.});self._settle(120);fixed.release()
            record['jaw_contacts']=self.jaw_contacts(0)
            if all(record['jaw_contacts']):
                self._activated=0
                self._contact_constraint=BoundedWeld(self.robot,self.robot.bodies['psm_tool_yaw_link'],self.needle_bodies['baseLink'],max_force=20.)
                self.attachments.append(self._contact_constraint)
            self._settle(240)
            if self._activated>=0 and not any(self.jaw_contacts(0)):self._release_arm(0)
            record['retained']=self._activated>=0
            if record['retained']:break
        else:raise RuntimeError(f'NeedleRegrasp reset failed after {self.max_init_attempts} physical attempts: {self.reset_attempts}')
        self.grasp_events.append({'event':'reset_grasp','arm':0,'step':0})
        self._settle(self.RESET_SETTLE_STEPS)
        self.goal=self._sample_goal();self._sample_goal_callback()
        return self._get_obs()

    def _settle(self,ticks):
        for _ in range(ticks):self.robot.step()

    def _sample_goal(self):
        # Upstream calls goal.clip without assigning the returned array.
        return self.workspace_limits2.mean(axis=1)+self.rng.randn(3)*.005*self.SCALING

    def _get_obs(self):
        obs=super()._get_obs();obs['achieved_goal']=obs['observation'][23:26].copy();return obs

    def _is_success(self,achieved,desired):return success(achieved,desired,scale=self.SCALING)
    def _meet_contact_constraint_requirement(self):return True

    def _sample_goal_callback(self):
        poses=self.robot.state.body_q.numpy()
        obj1=poses[self.needle_bodies['waypoint_5'],:3];obj2=poses[self.needle_bodies['waypoint_4'],:3]
        distance=np.linalg.norm(obj1-obj2);x,z=obj1[0],obj1[2];s=self.SCALING
        q1=Rotation.from_euler('xyz',[90,-30,90],degrees=True).as_quat()
        q2=Rotation.from_euler('xyz',[90,-150,90],degrees=True).as_quat()
        def pose(a,b,j1,j2):
            p1=self.pair.eef_from_tip(a,q1,0)[:3,3];p2=self.pair.eef_from_tip(b,q2,1)[:3,3]
            return np.r_[p1,-np.pi/6,j1,p2,-np.pi/6,j2]
        a0=[x+.002*s,distance/2,z];b0=[x-.002*s,-distance/2,z]
        a1=[x,distance/2,z];b1=[x+.002*s,-distance/2,z]
        a4=[x-.005*s,distance/2+.01*s,z];b4=[x+.005*s,-distance/2,z]
        self._waypoints=[pose(a0,b0,-.8,.8),pose(a1,b1,-.8,.8),pose(a1,b1,-.8,-.8),
                         pose(a1,b1,.8,-.8),pose(a4,b4,.8,-.8),pose(a4,self.goal,.8,-.8)]

    def get_oracle_action(self,obs):
        action=np.array([0.,0.,0.,0.,.8,0.,0.,0.,0.,-.8])
        for i,waypoint in enumerate(self._waypoints):
            if waypoint is None:continue
            reached=[]
            for arm in range(2):
                a=arm*5;o=arm*7
                delta=(waypoint[a:a+3]-obs['observation'][o:o+3])/.01/self.SCALING
                pitch=np.clip((waypoint[a+3]-obs['observation'][o+4])/np.deg2rad(15),-1,1)
                if np.abs(delta).max()>1:delta/=np.abs(delta).max()
                delta*=.5;action[a:a+5]=np.r_[delta,pitch,waypoint[a+4]]
                reached.append(np.linalg.norm(delta)*.01/.5<1e-4 and abs(pitch)<2.)
            if all(reached):self._waypoints[i]=None
            break
        return action

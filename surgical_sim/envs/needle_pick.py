"""SurRoL NeedlePick main-branch task; MIT, see licenses/surrol-MIT.txt.

Physical two-jaw contact is required before activation, followed by 5 mm
unscaled physical lift before optional weld stabilization, as in the source.
The default attachment enforces a 20-unit cap per linear/angular row. Its
split solve is not Bullet's coupled solve; contact/trajectory fidelity remains
experimental. The historical uncapped native weld is available explicitly.
The diagnostic 'none' mode disables stabilization to measure physical retention.
"""
import numpy as np
import newton
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from surgical_sim.backends.bounded_weld import BoundedWeld


def wrap(angle):return (angle+np.pi)%(2*np.pi)-np.pi

class NeedlePick(PsmEnv):
    OBJECT_NATIVE="needle_baseLink"
    STABILIZATION_LIFT=.005
    has_object=True
    block_gripper=False
    lock_yaw=False

    def __init__(self,seed=None,attachment='bounded',controller_factory=None):
        if attachment not in ('native','bounded','none'):raise ValueError(attachment)
        self.attachment_mode=attachment
        super().__init__(seed=seed,controller_factory=controller_factory)

    def _initial_position(self):
        w=self.workspace_limits1
        return [w[0,0],w[1,1],w[2].mean()]

    def _configure_scene(self,b):
        parent=b.body_label.index('psm/psm_tool_yaw_link')
        b.add_equality_constraint_weld(parent,self.needle_bodies['baseLink'],label='needle_grasp',enabled=False)
        for i,name in enumerate(b.joint_label):
            if 'psm/' not in name or b.joint_type[i]==newton.JointType.FIXED:continue
            d=b.joint_qd_start[i]
            if 'tool_gripper' in name:
                b.joint_effort_limit[d]=2.0
                b.joint_target_ke[d]=4000.0
                b.joint_target_kd[d]=40.0
            elif name in ('psm/psm_yaw_joint','psm/psm_pitch_end_joint','psm/psm_main_insertion_joint','psm/psm_tool_roll_joint','psm/psm_tool_pitch_joint','psm/psm_tool_yaw_joint'):
                b.joint_target_ke[d]=100000.0
                b.joint_target_kd[d]=400.0

    def _sample_goal(self):
        w=self.workspace_limits1
        return np.array([w[0].mean()+.01*self.rng.randn()*self.SCALING,
                         w[1].mean()+.01*self.rng.randn()*self.SCALING,w[2,1]-.04*self.SCALING])

    def _sample_goal_callback(self):
        m=self.robot.solver.mj_model
        self._weld=int(np.flatnonzero(m.eq_type==1)[0])
        self._activated=-1;self._contact_constraint=None
        self.grasp_events=[]
        self.attachments=[]
        obj=self._waypoint_pose();self._waypoint_z_init=float(obj[2])
        yaw_obj=Rotation.from_quat(obj[3:]).as_euler('xyz')[2]
        yaw_eef=Rotation.from_quat(self.robot.link_pose('psm_tool_yaw_link')[3:]).as_euler('xyz')[2]
        yaw=yaw_obj if abs(wrap(yaw_obj-yaw_eef))<abs(wrap(yaw_obj+np.pi-yaw_eef)) else wrap(yaw_obj+np.pi)
        x,y,z=obj[:3];s=self.SCALING
        self._waypoints=[np.array([x,y,z+(-.0007+.0102+.005)*s,yaw,.5]),
                         np.array([x,y,z+(-.0007+.0102)*s,yaw,.5]),
                         np.array([x,y,z+(-.0007+.0102)*s,yaw,-.5]),
                         np.r_[self.goal[:2],self.goal[2]+.0102*s,yaw,-.5]]
        mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._needle_native=int(np.flatnonzero(mapping==self.needle_bodies['baseLink'])[0])
        self._jaw_native=[m.body('psm_psm_tool_gripper1_link').id,m.body('psm_psm_tool_gripper2_link').id]

    def jaw_contacts(self):
        m=self.robot.solver.mj_model;data=self.robot.solver.mj_data
        touched=set()
        for contact in data.contact:
            bodies={int(m.geom_bodyid[int(g)]) for g in contact.geom}
            if self._needle_native in bodies:
                for jaw in self._jaw_native:
                    if jaw in bodies:touched.add(jaw)
        return [j in touched for j in self._jaw_native]

    def _before_step(self,action):
        if action[4]>=0:
            self._release()
        elif self._activated<0 and all(self.jaw_contacts()):
            self._activated=0
            self.grasp_events.append({'event':'contact_activation','height':float(self._waypoint_pose()[2])})

    def _release(self):
        if self._activated>=0:
            if isinstance(self._contact_constraint,BoundedWeld):self._contact_constraint.release()
            self.robot.solver.mj_data.eq_active[self._weld]=False
            self._activated=-1;self._contact_constraint=None
            self.grasp_events.append({'event':'release','height':float(self._waypoint_pose()[2])})

    def _step_callback(self):
        if self.attachment_mode=='none' or self._activated<0:return
        if self._contact_constraint is None:
            if self._meet_contact_constraint_requirement():
                if self.attachment_mode=='bounded':
                    attachment=BoundedWeld(self.robot,self.robot.bodies['psm_tool_yaw_link'],
                                           self.needle_bodies['baseLink'],max_force=20.)
                    self._contact_constraint=attachment
                    self.attachments.append(attachment)
                else:
                    parent=self.robot.link_pose('psm_tool_yaw_link')
                    child=self.robot.state.body_q.numpy()[self.needle_bodies['baseLink']]
                    r=Rotation.from_quat(parent[3:])
                    relative_pos=r.inv().apply(child[:3]-parent[:3])
                    relative_quat=(r.inv()*Rotation.from_quat(child[3:])).as_quat()
                    m=self.robot.solver.mj_model
                    m.eq_data[self._weld,3:6]=relative_pos
                    m.eq_data[self._weld,6:10]=relative_quat[[3,0,1,2]]
                    self.robot.solver.mj_data.eq_active[self._weld]=True
                    self._contact_constraint=self._weld
                self.grasp_events.append({'event':'stabilize_after_lift','height':float(self._waypoint_pose()[2])})
        elif not any(self.jaw_contacts()):self._release()

    def _meet_contact_constraint_requirement(self):
        return self._waypoint_pose()[2]>self._waypoint_z_init+self.STABILIZATION_LIFT*self.SCALING

    def get_oracle_action(self,obs):
        action=np.array([0.,0.,0.,0.,-.5])
        for i,waypoint in enumerate(self._waypoints):
            if waypoint is None:continue
            delta=(waypoint[:3]-obs['observation'][:3])/.01/self.SCALING
            yaw=np.clip(waypoint[3]-obs['observation'][5],-.4,.4)
            if np.abs(delta).max()>1:delta/=np.abs(delta).max()
            delta*=.4
            action=np.r_[delta,yaw,waypoint[4]]
            if np.linalg.norm(delta)*.01/.4<1e-4 and abs(yaw)<1e-2:self._waypoints[i]=None
            break
        return action

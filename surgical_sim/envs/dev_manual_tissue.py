"""Experimental assembly of the pinned Dev manual needle/tissue example.

Not registered as a Gym task: the source automated oracle is incomplete. Source
layout, direct targets and manual frame order are preserved; native controller
and loaded-contact trajectory parity are still unverified.
"""
import numpy as np
import newton
from scipy.spatial.transform import Rotation

from .psm import PsmEnv
from surgical_sim.backends.urdf_assets import root_inertial_frame
from surgical_sim.assets import asset_path
from surgical_sim.tasks.contracts import dev_psm_action_target
from surgical_sim.softbody.dev_layout import DevTissueLayout
from surgical_sim.softbody.initialization import source_particles
from surgical_sim.softbody.mpm import SurrolMPM
from surgical_sim.softbody.needle_scene import DevNeedleCollision
from surgical_sim.softbody.dev_loop import DevTissueLoop


class DevManualTissue(PsmEnv):
    ASSET_SOURCE='dev'
    RESET_SETTLE_STEPS=0
    OBJECT_URDF='needle/needle_40mm_RL.urdf'
    has_object=True
    block_gripper=False
    lock_yaw=False

    def __init__(self,seed=0,*,device='cpu',particles=24000):
        self._layout_seed=seed
        self._tissue_device=device
        self._particle_count=particles
        self.layout=DevTissueLayout.sample(seed)
        super().__init__(seed=seed)

    def _initial_position(self):
        return self.layout.initial_wrist_position.copy()

    def _scene(self,b):
        self._add_asset(b,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add_asset(b,'table/table.urdf',np.array([.5,0,.001])*5)
        self.goal_bodies=self._add_asset(b,'sphere/sphere.urdf',self.layout.goal)
        first_joint=b.joint_count
        self.ecm_bodies=self._add_asset(b,'ecm/ecm.urdf',np.array([.15,0,.8524])*5)
        # Source ECM QPOS=(0,.6,.04,0), with insertion scaled by five.
        initial={'ecm_yaw_joint':0.,'ecm_pitch_end_joint':.6,'ecm_main_insertion_joint':.2,
                 'ecm_tool_joint':0.,'ecm_pitch_front_joint':.6,'ecm_pitch_bottom_joint':-.6,
                 'ecm_pitch_top_joint':-.6,'ecm_pitch_back_joint':.6}
        for j in range(first_joint,b.joint_count):
            if b.joint_type[j]==newton.JointType.FIXED:continue
            name=b.joint_label[j].split('/')[-1]
            q=b.joint_q_start[j];d=b.joint_qd_start[j]
            b.joint_q[q]=initial[name];b.joint_target_pos[d]=initial[name]
            b.joint_target_ke[d]=4000.;b.joint_target_kd[d]=400.
        rotation=Rotation.from_quat(self.layout.needle_initial_rotation)
        inertial=root_inertial_frame(asset_path(self.OBJECT_URDF,'dev'))
        # _add_asset accepts link-frame pose; source resets the base COM to p.
        link_position=self.layout.needle_saved_position-rotation.apply(inertial[:3,3]*5)
        self.needle_bodies=self._add_asset(b,self.OBJECT_URDF,link_position,
            self.layout.needle_initial_rotation,True)
        self.needle_spawn=self.layout.needle_saved_position.copy()

    def _sample_goal(self):
        return self.layout.goal.copy()

    def _sample_goal_callback(self):
        self._activated=-1
        self._contact_constraint=None
        mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._needle_native=int(np.flatnonzero(mapping==self.needle_bodies['baseLink'])[0])
        m=self.robot.solver.mj_model
        self._jaw_native=[m.body(f'psm_psm_tool_gripper{i}_link').id for i in (1,2)]

    def _action_target(self,eef,action):
        return dev_psm_action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),action,
            self.workspace_limits1,self.locked_angles,scale=5.)

    def _before_step(self,action):
        if action[4]>=0:
            self._activated=-1
        elif self._activated<0:
            m=self.robot.solver.mj_model;touched=set()
            for contact in self.robot.solver.mj_data.contact:
                bodies={int(m.geom_bodyid[int(g)]) for g in contact.geom}
                if self._needle_native in bodies:touched.update(bodies & set(self._jaw_native))
            if all(j in touched for j in self._jaw_native):self._activated=0
        # No stabilization callback is run in the source manual frame loop.

    def reset(self,seed=None):
        if seed is not None:self._layout_seed=seed
        self.layout=DevTissueLayout.sample(self._layout_seed)
        PsmEnv.reset(self,seed=self._layout_seed)
        self._particle_rng=np.random.RandomState(self._layout_seed)
        self.tissue=SurrolMPM(self._new_particles(),young=self.layout.young,
            poisson=self.layout.poisson,device=self._tissue_device)
        jaws=[self.robot.bodies[f'psm_tool_gripper{i}_link'] for i in (1,2)]
        self.coupling=DevNeedleCollision(self.tissue,self.robot.model,self.needle_bodies['baseLink'],jaws,
            base=self.layout.tissue_base)
        self.threshold=.01
        self.loop=DevTissueLoop(self,self.coupling,reset_needle=self.reset_needle,reset_tissue=self.reset_tissue)
        self.robot.reset_free_body_pose(self.needle_bodies['baseLink'],self.layout.needle_interactive_position,
                                        self.layout.needle_interactive_rotation)
        return self._get_obs()

    def _new_particles(self):
        return source_particles(count=self._particle_count,seed=int(self._particle_rng.randint(0,2**31-1)))

    def reset_needle(self):
        self.robot.reset_free_body_pose(self.needle_bodies['baseLink'],self.layout.needle_saved_position,
                                        self.layout.needle_reset_rotation)

    def reset_tissue(self):
        self.tissue.reset(self._new_particles())

    def frame(self,command):
        self.loop.step(command)
        return self._get_obs()

    def step(self,action):
        raise NotImplementedError('Use frame(TissueInput) for the manual Dev workflow; automated task parity is not implemented')

    def get_oracle_action(self,obs):
        raise NotImplementedError('The pinned Dev automated oracle has an unset waypoint; only the manual workflow is assembled')

    def close(self):
        self.loop=None;self.coupling=None;self.tissue=None
        super().close()

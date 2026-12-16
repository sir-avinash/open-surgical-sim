"""Experimental Dev BiPegTransferRL with the source tuple-oracle interface."""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from .peg_transfer_bimanual import BiPegTransfer
from .dev_psm_rl import DevPsmRLMixin
from .dev_peg_transfer import source_rl_blocks
from .dev_needle_reach import DevNeedleReach
from .needle_pick import wrap
from surgical_sim.robots.dev_psm_pair import DevRL2PsmPair
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.backends.bounded_weld import BoundedWeld
from surgical_sim.tasks.dev_rl2_grasp import common_rigid_contacts,attachment_decision
from surgical_sim.tasks.dev_bipeg_transfer import waypoints,oracle


def source_bimanual_blocks(robot):
    """Use native convex detection to avoid the reproduced libccd penetration error."""
    import mujoco
    controller=source_rl_blocks(robot)
    robot.solver.mj_model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    return controller


class DevBiPegTransfer(BiPegTransfer):
    ASSET_SOURCE='dev'
    BOARD_FLOATING=True
    BLOCK_URDF='block/block_RL.urdf'
    max_episode_steps=100
    QPOS_ECM=DevNeedleReach.QPOS_ECM
    ACTION_ECM_SIZE=3
    haptic=True
    _add_ground=DevPsmRLMixin._add_ground
    command_ecm=DevNeedleReach.command_ecm
    _set_action_ecm=DevNeedleReach.command_ecm
    _reset_ecm_pos=DevNeedleReach._reset_ecm_pos

    def __init__(self,seed=None,controller_factory=source_bimanual_blocks):
        self.robot=None
        super().__init__(seed=seed,controller_factory=controller_factory)

    def _make_pair(self):
        pair=DevRL2PsmPair(scale=self.SCALING,scene_builder=self._scene,
            workspace_limits=[[[.5,.6],[0,.05],[.686,.745]],[[.5,.6],[-.05,0],[.686,.745]]],
            controller_factory=self.controller_factory,
            ecm_base_transform=wp.transform((.75,0,4.262),wp.quat_identity()))
        ecm=np.array(self.QPOS_ECM);ecm[2]*=self.SCALING
        pair.robot.reset_arm_joints('ecm',dict(zip(('ecm_yaw_joint','ecm_pitch_end_joint','ecm_main_insertion_joint','ecm_tool_joint'),ecm)))
        return pair

    def reset(self,seed=None):
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def _scene(self,b):
        super()._scene(b)
        arms={prefix:{name.split('/')[-1]:i for i,name in enumerate(b.body_label) if name.split('/')[-1].startswith(prefix+'_')}
              for prefix in ('psm','psm2','ecm')}
        self.source_bodies={0:self.plane_bodies,1:arms['psm'],2:self.table_bodies,4:arms['psm2'],5:arms['ecm'],6:self.board_bodies,
                            **{7+i:bodies for i,bodies in enumerate(self.block_bodies)}}

    def _get_obs(self):
        obs=super()._get_obs();poses=self.robot.state.body_q.numpy()
        for i,name in enumerate(self.WAYPOINT_NAMES):obs['observation'][26+6*i:29+6*i]=bullet_euler(poses[self.needle_bodies[name],3:])
        return obs

    def _sample_goal(self):
        # Dev's 100 kg board is loaded without useFixedBase; read settled pegs.
        poses=self.robot.state.body_q.numpy()
        self.peg_positions=np.array([poses[self.board_bodies[f'peg_{i+1}'],:3] for i in range(12)],dtype=np.float64)
        return super()._sample_goal()

    def _sample_goal_callback(self):
        poses=self.robot.state.body_q.numpy();objects=[];yaws=[]
        for arm in range(2):
            obj=poses[self.needle_bodies[f'waypoint_{arm+1}']];objects.append(obj[:3])
            yaw=bullet_euler(obj[3:])[2];eef=bullet_euler(self.robot.link_pose(self.pair.prefixes[arm]+'_tool_yaw_link')[3:])[2]
            yaws.append(yaw if abs(wrap(yaw-eef))<abs(wrap(yaw+np.pi-eef)) else wrap(yaw+np.pi))
        self.waypoint_noise=np.clip(.04*self.rng.random(3),-.04,.04)
        self._waypoints,self.subgoals=waypoints(objects,yaws,self.peg_positions[self._pegs[self.target_block+6]],self.goal,self.waypoint_noise,self.SCALING)
        self._waypoints_done=[False]*len(self._waypoints)
        mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._rigid_native={int(np.flatnonzero(mapping==b['baseLink'])[0]):7+i for i,b in enumerate(self.block_bodies)}

    def get_oracle_action(self,obs):return oracle(obs['observation'],self._waypoints,self._waypoints_done,self.SCALING)

    def _contacts_by_source_id(self,arm):
        m=self.robot.solver.mj_model;result=[[],[]]
        for contact in self.robot.solver.mj_data.contact:
            bodies={int(m.geom_bodyid[g]) for g in contact.geom}
            for i,jaw in enumerate(self._jaws[arm]):
                if jaw in bodies:result[i].extend(self._rigid_native[b] for b in bodies if b in self._rigid_native)
        return result

    def _set_action(self,action):
        info=self.pair.apply_action(action)
        for arm in range(2):
            if action[arm*5+4]>=0:self._release_arm(arm)
            elif self._activated<0 and common_rigid_contacts(*self._contacts_by_source_id(arm),range(7,13)):
                self._activated=arm;self.grasp_events.append(dict(event='contact_activation',arm=arm,step=self.elapsed_steps))
        return info

    def _step_callback(self):
        if self._activated<0:return
        decision=attachment_decision(*self._contacts_by_source_id(self._activated),range(7,13),
            selected_object=7+self.target_block,activated=self._activated,
            has_constraint=self._contact_constraint is not None,requirement_met=self._meet_contact_constraint_requirement())
        if decision.operation=='release':self._release_arm(self._activated)
        elif decision.operation=='create':
            parent=self.robot.bodies[self.pair.prefixes[self._activated]+'_tool_yaw_link']
            attachment=BoundedWeld(self.robot,parent,self.needle_bodies['baseLink'],max_force=decision.max_force)
            frame_body=self.block_bodies[decision.frame_body-7]['baseLink']
            mapping=self.robot.solver.mjc_body_to_newton.numpy()[0];native_frame=int(np.flatnonzero(mapping==frame_body)[0]);d=attachment.data
            rp=Rotation.from_matrix(d.xmat[attachment.native_parent].reshape(3,3))
            attachment.offset=rp.inv().apply(d.xipos[native_frame]-d.xipos[attachment.native_parent])
            attachment.relative_rotation=rp.inv()*Rotation.from_matrix(d.xmat[native_frame].reshape(3,3))
            self._contact_constraint=attachment;self.attachments.append(attachment)
            self.grasp_events.append(dict(event='source_rl2_attachment',arm=self._activated,step=self.elapsed_steps,
                frame_source_id=decision.frame_body,child_source_id=decision.child_body,max_force=decision.max_force))

    def _meet_contact_constraint_requirement(self):return True if self.haptic else super()._meet_contact_constraint_requirement()

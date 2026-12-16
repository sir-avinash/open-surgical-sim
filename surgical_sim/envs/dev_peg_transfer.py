"""Experimental Dev PegTransferRL, including the pinned RL_2 grasp behavior."""
import numpy as np
from scipy.spatial.transform import Rotation
from .psm import PsmEnv
from .peg_transfer import PegTransfer
from .dev_psm_rl import DevPsmRLMixin
from .dev_needle_reach import DevNeedleReach
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.backends.bounded_weld import BoundedWeld
from surgical_sim.tasks.contracts import dev_rl_psm_action_target
from surgical_sim.tasks.dev_rl2_grasp import common_rigid_contacts,attachment_decision


def source_rl_blocks(robot,*,controller_class=CoupledContactMotor):
    import mujoco
    controller=controller_class(robot);m=robot.solver.mj_model
    for i in range(m.ngeom):
        body=int(m.geom_bodyid[i])
        if m.body(body).name.startswith('block') and m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_margin[i]=.001;controller.surface_margins[i]=.001
            m.body_margin[body]=max(m.body_margin[body],.001)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)|int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    return controller


def source_single_arm_blocks(robot):
    """Use native convex detection for the source RL block grasp geometry."""
    import mujoco
    controller=source_rl_blocks(robot)
    robot.solver.mj_model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    return controller


class DevPegTransfer(DevPsmRLMixin,PegTransfer):
    ASSET_SOURCE='dev'
    ROBOT_URDF='psm/psm_RL.urdf'
    BOARD_URDF='peg_board/peg_board_org.urdf'
    BLOCK_URDF='block/block_RL.urdf'
    QPOS_ECM=DevNeedleReach.QPOS_ECM
    ACTION_ECM_SIZE=3
    haptic=True
    _make_robot=DevNeedleReach._make_robot
    command_ecm=DevNeedleReach.command_ecm
    _set_action_ecm=DevNeedleReach.command_ecm
    _set_action=PsmEnv._set_action

    def __init__(self,seed=None,controller_factory=source_single_arm_blocks):
        super().__init__(seed=seed,attachment='bounded',controller_factory=controller_factory)

    def _action_target(self,eef,action):
        return dev_rl_psm_action_target(eef[:3],Rotation.from_quat(eef[3:]).as_euler('xyz'),
            action,self.workspace_limits1,self.locked_angles,source_module='psm_env_RL_2',scale=self.SCALING)

    def _scene(self,b):
        super()._scene(b)
        arms={prefix:{name.split('/')[-1]:i for i,name in enumerate(b.body_label)
                      if name.split('/')[-1].startswith(prefix+'_')} for prefix in ('psm','ecm')}
        self.source_bodies={0:self.plane_bodies,1:arms['psm'],2:self.table_bodies,
                            4:arms['ecm'],5:self.board_bodies,
                            **{6+i:bodies for i,bodies in enumerate(self.block_bodies)}}

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._rigid_native={int(np.flatnonzero(mapping==b['baseLink'])[0]):6+i for i,b in enumerate(self.block_bodies)}

    def _contacts_by_source_id(self):
        m=self.robot.solver.mj_model;result=[[],[]]
        for c in self.robot.solver.mj_data.contact:
            bodies={int(m.geom_bodyid[g]) for g in c.geom}
            for i,jaw in enumerate(self._jaw_native):
                if jaw in bodies:result[i].extend(self._rigid_native[b] for b in bodies if b in self._rigid_native)
        return result

    def _before_step(self,action):
        if action[4]>=0:self._release()
        elif self._activated<0 and common_rigid_contacts(*self._contacts_by_source_id(),range(6,10)):
            self._activated=0
            self.grasp_events.append(dict(event='contact_activation',height=float(self._waypoint_pose()[2])))

    def _step_callback(self):
        contacts=self._contacts_by_source_id();rigid=range(6,10)
        decision=attachment_decision(*contacts,rigid,selected_object=6+self.target_block,
            activated=self._activated,has_constraint=self._contact_constraint is not None,
            requirement_met=self._meet_contact_constraint_requirement())
        if decision.operation=='release':self._release()
        elif decision.operation=='create':
            parent=self.robot.bodies['psm_tool_yaw_link'];child=self.needle_bodies['baseLink']
            attachment=BoundedWeld(self.robot,parent,child,max_force=decision.max_force)
            frame_body=self.block_bodies[decision.frame_body-6]['baseLink']
            mapping=self.robot.solver.mjc_body_to_newton.numpy()[0]
            native_frame=int(np.flatnonzero(mapping==frame_body)[0]);d=attachment.data
            rp=Rotation.from_matrix(d.xmat[attachment.native_parent].reshape(3,3))
            attachment.offset=rp.inv().apply(d.xipos[native_frame]-d.xipos[attachment.native_parent])
            attachment.relative_rotation=rp.inv()*Rotation.from_matrix(d.xmat[native_frame].reshape(3,3))
            self._contact_constraint=attachment;self.attachments.append(attachment)
            self.grasp_events.append(dict(event='source_rl2_attachment',frame_source_id=decision.frame_body,
                child_source_id=decision.child_body,max_force=decision.max_force))

    def _meet_contact_constraint_requirement(self):
        if self.haptic:return bool(common_rigid_contacts(*self._contacts_by_source_id(),range(6,10)))
        return super()._meet_contact_constraint_requirement()

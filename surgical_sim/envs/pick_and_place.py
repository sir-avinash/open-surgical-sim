"""Experimental Dev PickAndPlaceRL runtime with source dual-object attachments."""
import numpy as np
from .pick_and_place_scene import PickAndPlaceScene
from .psm import PsmEnv
from surgical_sim.backends.bounded_weld import BoundedWeld
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.tasks.pick_place_attachments import PickPlaceAttachments


class PickAndPlace(PickAndPlaceScene):
    def __init__(self,seed=None):
        self.attachments=None;self._current_action=None
        super().__init__(seed=seed,controller_factory=CoupledContactMotor)

    def reset(self,seed=None):
        if self.attachments is not None:self.attachments.close()
        # Source construction doesn't settle; subsequent episode resets do.
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        self._current_action=None
        return super().reset(seed=seed)

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        _,points,_=self._object_state()
        robot=self.robot
        def factory(index):
            return BoundedWeld(robot,robot.bodies['psm_tool_yaw_link'],self.object_bodies[index]['baseLink'],max_force=20.)
        self.attachments=PickPlaceAttachments(factory,points[:,2])
        mapping=robot.solver.mjc_body_to_newton.numpy()[0]
        self._object_native=[int(np.flatnonzero(mapping==b['baseLink'])[0]) for b in self.object_bodies]
        self._jaw_native=[robot.solver.mj_model.body(f'psm_psm_tool_gripper{i}_link').id for i in (1,2)]

    def object_contacts(self):
        model=self.robot.solver.mj_model;touch=[False,False]
        for contact in self.robot.solver.mj_data.contact:
            bodies={int(model.geom_bodyid[int(g)]) for g in contact.geom}
            if bodies.intersection(self._jaw_native):
                for i,body in enumerate(self._object_native):touch[i]|=body in bodies
        return touch

    def _before_step(self,action):
        self._current_action=action.copy()
        self.attachments.command(action[4],blocked=self.block_gripper)

    def _step_callback(self):
        _,points,_=self._object_state()
        self.attachments.update(points[:,2],self.object_contacts(),
            None if self._current_action is None else self._current_action[4],blocked=self.block_gripper)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.ndim>1:action=action.squeeze(axis=-1)
        if action.shape!=(5,) or not np.isfinite(action).all():raise ValueError('Expected finite action (5,)')
        return PsmEnv.step(self,np.clip(action,-1,1))

    def close(self):
        if self.attachments is not None:self.attachments.close()
        super().close()

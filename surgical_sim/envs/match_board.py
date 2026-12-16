"""Experimental, unregistered MatchBoardRL runtime for physical validation.

Uses CPU-assisted Warp forces and Newton contacts. Loaded source equivalence
is not established. The pinned task's default physical-contact mode is used.
"""
import numpy as np
from .match_board_scene import MatchBoardScene
from .psm import PsmEnv
from surgical_sim.backends.warp_response_motor import WarpResponseMotor
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.backends.warp_contacts import touching_bodies
from surgical_sim.tasks.match_board_attachment import MatchBoardAttachment


class MatchBoard(MatchBoardScene):
    def __init__(self,seed=None,controller_factory=None):
        self.attachment=None
        super().__init__(seed=seed,controller_factory=controller_factory or WarpResponseMotor)

    def reset(self,seed=None):
        if self.attachment is not None:self.attachment.close()
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        self.attachment_history=[]
        robot=self.robot
        def factory():
            weld=WarpBoundedWeld(robot,robot.bodies['psm_tool_yaw_link'],self.needle_bodies['baseLink'])
            self.attachment_history.append(weld)
            return weld
        def collision(enabled):
            # Default physical mode never disables pairs. Source release enables
            # them again, which is already their state here.
            if not enabled:raise NotImplementedError('Approximate contact mode is not implemented')
        self.attachment=MatchBoardAttachment(factory,collision,self.initial_waypoint_height)

    def object_contacts(self):
        return touching_bodies(self.robot.solver,
            [self.robot.bodies[f'psm_tool_gripper{i}_link'] for i in (1,2)],
            self.needle_bodies.values())

    def _before_step(self,action):
        self.attachment.command(action[4],self.object_contacts(),blocked=self.block_gripper)

    def _step_callback(self):
        self.attachment.update(self._object_state()[1][2],self.object_contacts(),
            blocked=self.block_gripper,has_object=self.has_object)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.ndim>1:action=action.squeeze(axis=-1)
        if action.shape!=(5,) or not np.isfinite(action).all():raise ValueError('Expected finite action (5,)')
        return PsmEnv.step(self,np.clip(action,-1,1))

    def close(self):
        if self.attachment is not None:self.attachment.close()
        super().close()

"""Experimental MatchBoardPanelRL runtime: PSM, letter C and a three-lid board.

The source never creates a stabilization attachment here (its base contact
requirement returns False), so every grasp is jaw friction and the only task
coupling is contact. The board lids keep Bullet's default zero-velocity joint
motors. Loaded source parity is incomplete.
"""
from dataclasses import replace
import numpy as np
from .match_board_panel_scene import MatchBoardPanelScene
from .match_board_physical import MatchBoardMotor
from .psm import PsmEnv

# Bullet's default joint motor: max impulse 1 per solver step at 1/240 s.
LID_HOLD_FORCE=240.


class MatchBoardPanelMotor(MatchBoardMotor):
    """Persistent-witness coupled motor plus Bullet's default hold on the board lids."""
    def __init__(self,robot):
        super().__init__(robot)
        for label in robot.builder.joint_label:
            if label.startswith('board/') and label.endswith(tuple(f'lid_joint_{n}' for n in (3,9,15))):
                self.hold_joint(label,LID_HOLD_FORCE)


class MatchBoardPanel(MatchBoardPanelScene):
    CONTACT_PROFILE=replace(MatchBoardPanelScene.CONTACT_PROFILE,jaw_box_margin=.001)

    def __init__(self,seed=None):
        super().__init__(seed=seed,controller_factory=MatchBoardPanelMotor)

    def reset(self,seed=None):
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.ndim>1:action=action.squeeze(axis=-1)
        if action.shape!=(5,) or not np.isfinite(action).all():raise ValueError('Expected finite action (5,)')
        return PsmEnv.step(self,np.clip(action,-1,1))

"""Explicitly experimental MatchBoardRL profile; loaded source parity is incomplete."""
from dataclasses import replace
from .match_board import MatchBoard as BaseMatchBoard
from surgical_sim.backends.warp_manifold_motor import WarpManifoldMotor


class MatchBoardMotor(WarpManifoldMotor):
    force_mode='persistent'
    witness_force_points=True
    spinning_friction=True


class MatchBoard(BaseMatchBoard):
    """Source interfaces with Newton contacts and the CPU Warp coupled solve.

    All nine source outcomes/action counts match after geometry restoration.
    Trajectories differ. No force, haptic or visual parity claim.
    """
    CONTACT_PROFILE=replace(BaseMatchBoard.CONTACT_PROFILE,jaw_box_margin=.001)

    def __init__(self,seed=None):
        super().__init__(seed=seed,controller_factory=MatchBoardMotor)

    def object_contacts(self):
        return self.robot.motor_controller.persistent_contacts(
            [self.robot.bodies[f'psm_tool_gripper{i}_link'] for i in (1,2)],
            self.needle_bodies.values())

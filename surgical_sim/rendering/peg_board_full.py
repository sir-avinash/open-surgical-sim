"""USD/ECM bridge for the unregistered bimanual full-DoF peg board.

Newton owns time and dynamics. Source task texture overrides use authored UVs;
missing source UVs are reported. Visual/material parity remains unverified.
"""
from .needle_rings import NeedleRingsView


class PegBoardFullView(NeedleRingsView):
    def __init__(self,env,stage,*,root='/PegBoardFull',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

"""USD/ECM view for unregistered interactive Match Board tasks.

Uses the same source camera convention and reset-aware Newton geometry bridge
as NeedleRings. An active Isaac app is required by the default camera factory.
"""
from .needle_rings import NeedleRingsView


class MatchBoardInteractiveView(NeedleRingsView):
    def __init__(self,env,stage,*,root='/MatchBoardInteractive',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

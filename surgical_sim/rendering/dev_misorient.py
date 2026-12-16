"""ECM camera view for the Dev MisOrient source cube scene."""
from .needle_rings import NeedleRingsView


class DevMisOrientView(NeedleRingsView):
    def __init__(self,env,stage,*,root='/DevMisOrient',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

"""Source external camera for the registered Dev bimanual Peg Board task."""
import numpy as np
from .dev_match_board import DevMatchBoardView


class DevBiPegBoardView(DevMatchBoardView):
    def __init__(self,env,stage,*,root='/DevBiPegBoard',**kwargs):
        super().__init__(env,stage,root=root,**kwargs)

    def _source_bodies(self):return self.env.source_bodies

    def _sync_camera(self):
        from pxr import Gf
        scale=self.env.SCALING;target=np.array([-.05,0,.395])*scale
        eye=target+.85*scale*np.array([np.cos(np.pi/6),0,np.sin(np.pi/6)])
        self.camera.transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())

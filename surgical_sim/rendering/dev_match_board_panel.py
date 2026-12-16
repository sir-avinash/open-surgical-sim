"""Pinned Dev MatchBoardPanelRL external camera and six-component goal marker."""
import numpy as np
from .dev_psm_external import DevPsmExternalView
from .needle_rings import NeedleRingsView


class DevMatchBoardPanelView(DevPsmExternalView):
    def __init__(self,env,stage,*,root='/DevMatchBoardPanel',**kwargs):
        super().__init__(env,stage,root=root,**kwargs)

    def _source_bodies(self):
        env=self.env
        arm={name:i for i,name in enumerate(env.robot.model.body_label)
             if name.split('/')[-1].startswith('psm_')}
        return {0:env.plane_bodies,1:arm,2:env.table_bodies,4:env.board_bodies,5:env.needle_bodies}

    def _build(self):
        from pxr import UsdGeom
        super()._build()
        # The rigid scene retains its original zero-position visual sphere.
        # Hide that copy and render the source callback's goal pose separately.
        for body in self.env.goal_bodies.values():
            prim=self.stage.GetPrimAtPath(f'{self.root}/body_{body}')
            if prim:UsdGeom.Imageable(prim).MakeInvisible()

    def _sync_camera(self):
        from pxr import Gf
        scale=self.env.SCALING;angle=np.deg2rad(32.)
        target=np.array([-.02,.015,.330])*scale
        eye=target+.87*scale*np.array([np.cos(angle),0,np.sin(angle)])
        self.camera.transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())

    def sync(self):
        from pxr import Gf
        NeedleRingsView.sync(self)
        self.marker_translation.Set(Gf.Vec3d(*map(float,self.env.goal[:3])))

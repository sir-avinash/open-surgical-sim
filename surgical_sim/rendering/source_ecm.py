"""Pinned main ECM external/composite image layout, independent of physics."""
import numpy as np
from .factory import create_view

MAIN_ECM={'ECMReach','MisOrient','StaticTrack','ActiveTrack'}


def validate_source_layout(env):
    cls=type(env)
    if cls.__module__ not in {'surgical_sim.envs.ecm_reach','surgical_sim.envs.ecm_misorient',
                              'surgical_sim.envs.ecm_static_track','surgical_sim.envs.ecm_active_track'} or cls.__name__ not in MAIN_ECM:
        raise NotImplementedError('Source composite layout currently supports only the four main ECM tasks')


class SourceECMView:
    def __init__(self,env,stage=None,*,camera_factory=None):
        validate_source_layout(env)
        if camera_factory is None:
            from .isaac_camera import IsaacEcmCamera
            camera_factory=IsaacEcmCamera
        self.env=env;self.factory=camera_factory;self.external=None;self.base=None;self.closed=False
        self.composite=type(env).__name__!='ECMReach'
        try:
            self.base=create_view(env,stage,width=480,height=480,camera_factory=camera_factory)
            self.root=self.base.root;self.stage=self.base.stage
            self._build_external()
        except Exception:
            self.close();raise

    @property
    def camera(self):return self.base.camera

    def _build_external(self):
        from pxr import Gf
        self.external=self.factory(self.stage,path=self.root+'/External',width=640,height=480,
                                   vertical_fov=45.,clipping=(.1,20.))
        for path,source_id in self.base.camera.object_paths.items():
            self.external.register_object(self.stage.GetPrimAtPath(path),source_id)
        scale=self.env.SCALING;target=np.array([.27,-.20,.55])*scale
        yaw=np.deg2rad(150);elevation=np.deg2rad(30)
        eye=target+1.8*scale*np.array([np.sin(yaw)*np.cos(elevation),-np.cos(yaw)*np.cos(elevation),np.sin(elevation)])
        self.external.transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())

    def capture(self):
        if self.closed:raise RuntimeError('View is closed')
        rebuild=self.base.scene.model is not self.env.robot.model
        if rebuild:self.external.close();self.external=None
        self.base.sync()
        if rebuild:self._build_external()
        left=self.external.capture()
        if not self.composite:return left
        right=self.base.camera.capture()
        return {name:np.concatenate((left[name],right[name]),axis=1) for name in ('rgb','depth','mask')}

    def close(self):
        if self.closed:return
        self.closed=True
        if self.external is not None:self.external.close();self.external=None
        if self.base is not None:self.base.close()

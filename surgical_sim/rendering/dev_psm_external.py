"""Source external camera for Dev RL NeedlePick and rigid GauzeRetrieve."""
import numpy as np
from .dev_needle_reach import DevNeedleReachView


class DevPsmExternalView(DevNeedleReachView):
    def __init__(self,env,stage,*,root='/DevPsmExternal',width=640,height=480,camera_factory=None):
        if camera_factory is None:
            from .isaac_camera import IsaacEcmCamera
            def camera_factory(stage,**kwargs):
                return IsaacEcmCamera(stage,vertical_fov=45.,clipping=(.1,20.),**kwargs)
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

    def _source_bodies(self):
        env=self.env
        arm={name:i for i,name in enumerate(env.robot.model.body_label)
             if name.split('/')[-1].startswith('psm_')}
        return {0:env.plane_bodies,1:arm,2:env.table_bodies,4:env.tray_bodies,5:env.needle_bodies}

    def _sync_camera(self):
        from pxr import Gf
        # psm_env_RL: target=(-.05,0,.375)*scale, distance=.81*scale,
        # yaw=90, pitch=-30, roll=0, Z up. No Bullet dependency at runtime.
        scale=self.env.SCALING
        target=np.array([-.05,0,.375])*scale
        eye=target+.81*scale*np.array([np.cos(np.pi/6),0,np.sin(np.pi/6)])
        world=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
        self.camera.transform.Set(world)

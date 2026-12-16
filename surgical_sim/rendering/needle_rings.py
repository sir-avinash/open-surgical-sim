"""Live USD geometry and ECM camera adapter for the experimental NeedleRings task.

Requires an active Isaac Sim app for the default RGB/depth/mask camera. Newton
owns physics and time; capture only synchronizes the stage and reads sensors.
"""
from .newton_scene import NewtonUsdScene


class NeedleRingsView:
    def __init__(self,env,stage,*,root='/NeedleRings',width=256,height=256,camera_factory=None):
        if camera_factory is None:
            from .isaac_camera import IsaacEcmCamera
            camera_factory=IsaacEcmCamera
        self.env,self.stage,self.root=env,stage,root
        self.width,self.height=width,height
        self.camera_factory=camera_factory;self.scene=None;self.camera=None;self.closed=False
        self.sync()

    def _build(self):
        self.scene=NewtonUsdScene(self.stage,self.env.robot.model,root=self.root)
        try:
            self.camera=self.camera_factory(self.stage,path=self.root+'/ECM',width=self.width,height=self.height)
            for source_id,bodies in self._source_bodies().items():
                for body in bodies.values():
                    if body in self.scene.body_ops:self.scene.register_body(self.camera,body,source_id)
        except Exception:
            if self.camera is not None:self.camera.close();self.camera=None
            self.scene.close();self.scene=None
            raise

    def sync(self):
        if self.closed:raise RuntimeError('View is closed')
        if self.env.robot is None:raise RuntimeError('Environment is closed')
        if self.scene is not None and self.scene.model is not self.env.robot.model:
            self.camera.close();self.camera=None;self.scene.close();self.scene=None
        if self.scene is None:self._build()
        self.scene.sync(self.env.robot.state)
        self._sync_camera()

    def _source_bodies(self):return self.env.source_bodies

    def _sync_camera(self):
        self.camera.set_pose(self.env.robot.link_pose('ecm_end_link'),self.env.robot.link_pose('ecm_tip_link')[:3])

    def capture(self):
        self.sync()
        return self.camera.capture()

    def close(self):
        if self.closed:return
        if self.camera is not None:self.camera.close();self.camera=None
        if self.scene is not None:self.scene.close();self.scene=None
        self.closed=True

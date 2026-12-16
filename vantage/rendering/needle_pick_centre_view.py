"""Rollout view for NeedlePickCentre: no goal marker, camera on the arm-base side.

The stock Dev/Main PSM external view draws a translucent red goal sphere (DevNeedleReachView)
and looks at the workspace from +x, so the tool shaft (base at x=0.25, tip at x~2.75) points at
the viewer. This view derives from NeedleRingsView directly (no marker is ever created) and
places the camera at -x (the arm-base side) with the same 30 deg elevation; Presentation then
raises it to its 45 deg minimum exactly as for the other tasks.
"""
import numpy as np
from surgical_sim.rendering.needle_rings import NeedleRingsView


class NeedlePickCentreView(NeedleRingsView):
    def __init__(self, env, stage, *, root='/NeedlePickCentre', width=848, height=480, camera_factory=None):
        if camera_factory is None:
            from surgical_sim.rendering.isaac_camera import IsaacEcmCamera
            def camera_factory(stage, **kw):
                return IsaacEcmCamera(stage, vertical_fov=45., clipping=(.1, 20.), **kw)
        super().__init__(env, stage, root=root, width=width, height=height, camera_factory=camera_factory)

    def _source_bodies(self):
        env = self.env
        arm = {name: i for i, name in enumerate(env.robot.model.body_label) if name.split('/')[-1].startswith('psm_')}
        return {1: arm, 2: env.table_bodies, 4: env.tray_bodies, 5: env.needle_bodies}

    def _build(self):
        super()._build()
        ground = self.stage.GetPrimAtPath(self.root + '/static')
        if ground:self.camera.register_object(ground, 0)

    def _sync_camera(self):
        from pxr import Gf
        s = self.env.SCALING
        target = np.array([-.05, 0, .375]) * s
        eye = target + .81 * s * np.array([-np.cos(np.pi / 6), 0, np.sin(np.pi / 6)])
        self.camera.transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())

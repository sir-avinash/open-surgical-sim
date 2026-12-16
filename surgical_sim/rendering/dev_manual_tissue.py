"""Reset-aware view of the manual tissue scene; capture never steps physics.

Uses the pinned screenshot camera, not the commanded ECM. Callers own lighting,
the Isaac application, the environment and this view's close() lifecycle.
"""
import numpy as np
from .newton_scene import NewtonUsdScene
from .tissue import TissueUsdMesh
from surgical_sim.softbody.dev_camera import DevScreenshotCamera


class DevManualTissueView:
    def __init__(self, env, stage, *, root='/DevTissue', width=1024, height=1024,
                 deformation_colors=False, camera_factory=None):
        from pxr import UsdGeom
        if stage.GetPrimAtPath(root):
            raise ValueError(f'USD prim already exists: {root}')
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.):
            raise ValueError('Tissue view requires meter units')
        if camera_factory is None:
            from .isaac_camera import IsaacEcmCamera
            camera_factory = IsaacEcmCamera
        self.env, self.stage, self.root = env, stage, root
        self.width, self.height = width, height
        self.deformation_colors = deformation_colors
        self.camera_factory = camera_factory
        self.rigid = self.tissue = self.camera = None
        self.closed = False
        try:
            self.sync()
        except Exception:
            self.close()
            raise

    def _clear(self):
        from contextlib import ExitStack
        with ExitStack() as cleanup:
            cleanup.callback(self.stage.RemovePrim, self.root)
            for name in ('rigid', 'tissue', 'camera'):
                resource = getattr(self, name)
                if resource is not None:
                    cleanup.callback(resource.close)
                    setattr(self, name, None)

    def sync(self):
        from pxr import UsdGeom, Gf
        if self.closed:
            raise RuntimeError('View is closed')
        if self.env.robot is None or self.env.tissue is None:
            raise RuntimeError('Environment is closed')
        if self.rigid is not None and self.rigid.model is not self.env.robot.model:
            self._clear()
        if self.rigid is None:
            UsdGeom.Xform.Define(self.stage, self.root)
            try:
                self.rigid = NewtonUsdScene(self.stage, self.env.robot.model, root=self.root+'/Rigid')
                self.tissue = TissueUsdMesh(self.stage, path=self.root+'/Tissue')
                source = DevScreenshotCamera.from_tissue_base(self.env.layout.tissue_base)
                self.camera = self.camera_factory(self.stage, path=self.root+'/Camera',
                    width=self.width, height=self.height, vertical_fov=source.vertical_fov,
                    clipping=(source.near, source.far))
                self.camera.register_object(self.tissue.root, 7)
                for i in (1, 2):
                    self.rigid.register_body(self.camera, self.env.robot.bodies[f'psm_tool_gripper{i}_link'], 8)
                self.rigid.register_body(self.camera, self.env.needle_bodies['baseLink'], 9)
            except Exception:
                self._clear()
                raise
        self.rigid.sync(self.env.robot.state)
        self.tissue.sync(self.env.tissue, base=self.env.layout.tissue_base,
                         deformation_colors=self.deformation_colors)
        view, _ = DevScreenshotCamera.from_tissue_base(self.env.layout.tissue_base).matrices()
        self.camera.transform.Set(Gf.Matrix4d(np.linalg.inv(view).T.tolist()))

    def capture(self):
        self.sync()
        return self.camera.capture()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._clear()

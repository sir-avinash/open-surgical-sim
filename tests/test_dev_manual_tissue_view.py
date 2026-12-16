"""CPU geometry/lifecycle checks; no Isaac image-annotator claims."""
import unittest
import numpy as np
from pxr import Usd, UsdGeom
from surgical_sim.envs.dev_manual_tissue import DevManualTissue
from surgical_sim.rendering.factory import create_view
from surgical_sim.softbody.dev_camera import DevScreenshotCamera
from tests.test_needle_rings_view import ProjectionCamera


class SourceCamera(ProjectionCamera):
    def __init__(self, *args, vertical_fov, clipping, **kwargs):
        super().__init__(*args, **kwargs)
        self.fov, self.clipping = vertical_fov, clipping


class TissueViewTests(unittest.TestCase):
    def test_state_preservation_and_both_reset_paths(self):
        env = DevManualTissue(seed=0, particles=256, device='cpu')
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        view = None
        try:
            view = create_view(env, stage, camera_factory=SourceCamera, deformation_colors=True)
            before = {k:getattr(env.tissue,k).numpy().copy() for k in ('x','v','C','F')}
            poses = env.robot.state.body_q.numpy().copy()
            velocities = env.robot.state.body_qd.numpy().copy()
            self.assertEqual(view.capture(), {'projection_only': True})
            for k, array in before.items():
                np.testing.assert_array_equal(getattr(env.tissue,k).numpy(), array)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(), poses)
            np.testing.assert_array_equal(env.robot.state.body_qd.numpy(), velocities)
            self.assertEqual(set(view.camera.objects.values()), {7,8,9})
            self.assertEqual(view.camera.fov, 50.)
            self.assertEqual(view.camera.clipping, (.01,20.))
            matrix, _ = DevScreenshotCamera.from_tissue_base(env.layout.tissue_base).matrices()
            np.testing.assert_allclose(np.array(view.camera.transform.Get()), np.linalg.inv(matrix).T)
            camera = view.camera
            env.reset_tissue(); view.capture()
            self.assertIs(view.camera, camera)
            env.reset(seed=1); view.capture()
            self.assertTrue(camera.closed)
            self.assertIsNot(view.camera, camera)
            self.assertIs(view.rigid.model, env.robot.model)
            with self.assertRaises(ValueError):
                create_view(env, stage, camera_factory=SourceCamera)
            self.assertTrue(stage.GetPrimAtPath('/DevTissue'))
        finally:
            if view is not None: view.close()
            env.close()
        view.close()
        self.assertFalse(stage.GetPrimAtPath('/DevTissue'))
        with self.assertRaisesRegex(RuntimeError, 'closed'): view.capture()

    def test_failed_camera_construction_removes_owned_geometry(self):
        env = DevManualTissue(seed=0, particles=256, device='cpu')
        stage = Usd.Stage.CreateInMemory(); UsdGeom.SetStageMetersPerUnit(stage, 1.)
        def fail(*args, **kwargs): raise RuntimeError('camera failure')
        try:
            with self.assertRaisesRegex(RuntimeError, 'camera failure'):
                create_view(env, stage, camera_factory=fail)
            self.assertFalse(stage.GetPrimAtPath('/DevTissue'))
        finally: env.close()


if __name__ == '__main__': unittest.main()

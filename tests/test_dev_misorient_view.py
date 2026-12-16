"""CPU USD texture/ID checks, without Isaac image annotators."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.dev_ecm_misorient import DevMisOrient
from surgical_sim.rendering.dev_misorient import DevMisOrientView
from tests.test_needle_rings_view import ProjectionCamera


class DevMisOrientViewTests(unittest.TestCase):
    def test_all_source_cubes_are_textured_and_capture_preserves_physics(self):
        env=DevMisOrient(seed=0);stage=Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
        view=DevMisOrientView(env,stage,camera_factory=ProjectionCamera)
        try:
            before=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertEqual(set(view.camera.objects.values()),set(range(146)))
            self.assertFalse(view.scene.unhandled_textures)
            bodies=env.robot.model.shape_body.numpy()
            for cube in env.cube_bodies:
                visible=[i for i in view.scene.shape_paths if bodies[i] in cube.values()]
                self.assertTrue(visible)
                self.assertTrue(all(i in view.scene.texture_paths for i in visible))
            old=view.camera;env.reset(seed=0);view.capture();self.assertTrue(old.closed)
        finally:view.close();env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevMisOrient'))


if __name__=='__main__':unittest.main()

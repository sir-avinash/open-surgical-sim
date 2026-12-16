"""CPU USD checks; actual Isaac image validation remains separate."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom,UsdShade
from surgical_sim.assets import asset_path
from surgical_sim.envs.dev_needle_reach import DevNeedleReach
from surgical_sim.rendering.dev_needle_reach import DevNeedleReachView
from tests.test_needle_rings_view import ProjectionCamera


class DevReachViewTests(unittest.TestCase):
    def test_source_marker_floor_camera_and_reset_lifecycle(self):
        env=DevNeedleReach(seed=0)
        stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,'Z')
        view=DevNeedleReachView(env,stage,camera_factory=ProjectionCamera)
        try:
            state=env.robot.state.body_q.numpy().copy();velocity=env.robot.state.body_qd.numpy().copy()
            self.assertEqual(view.capture(),{'projection_only':True})
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),state)
            np.testing.assert_array_equal(env.robot.state.body_qd.numpy(),velocity)
            self.assertEqual(set(view.camera.objects.values()),set(range(7)))
            self.assertAlmostEqual(view.marker.GetRadiusAttr().Get(),.015)
            np.testing.assert_array_equal(view.marker.GetDisplayColorAttr().Get(),[(1,0,0)])
            np.testing.assert_array_equal(view.marker.GetDisplayOpacityAttr().Get(),[.5])
            material,_=UsdShade.MaterialBindingAPI(view.marker.GetPrim()).ComputeBoundMaterial()
            self.assertEqual(str(material.GetPath()),'/DevNeedleReach/GoalMaterial')
            surface=UsdShade.Shader.Get(stage,'/DevNeedleReach/GoalMaterial/Surface')
            self.assertEqual(surface.GetInput('opacity').Get(),.5)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
            self.assertFalse(view.scene.unhandled_textures)
            self.assertIn(asset_path('texture/wood.jpg','dev'),view.scene.texture_paths.values())
            plane=env.plane_bodies['planeLink']
            self.assertAlmostEqual(float(state[plane,2]),-.001,places=7)
            forward=-np.linalg.inv(view.camera.view)[:3,2]
            direction=env.robot.link_pose('ecm_tip_link')[:3]-env.robot.link_pose('ecm_end_link')[:3]
            np.testing.assert_allclose(forward,direction/np.linalg.norm(direction),atol=1e-6)
            old=view.camera;env.reset(seed=1);view.capture()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
            self.assertIs(view.scene.model,env.robot.model)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
            env._reset_ecm_pos();view.capture()
            self.assertTrue(np.isfinite(view.camera.view).all())
        finally:view.close();view.close();env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevNeedleReach'))
        with self.assertRaises(RuntimeError):view.capture()


if __name__=='__main__':unittest.main()

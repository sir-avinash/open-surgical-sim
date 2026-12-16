"""Main ECM camera scene/reset contracts without Kit image annotators."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.ecm_reach import ECMReach
from surgical_sim.envs.ecm_misorient import MisOrient
from surgical_sim.rendering.factory import create_view
from tests.test_needle_rings_view import ProjectionCamera


class MainECMViewTests(unittest.TestCase):
    def test_goal_or_intentionally_empty_scene(self):
        for cls in (ECMReach,MisOrient):
            with self.subTest(task=cls.__name__):
                env=cls(seed=0);stage=Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
                view=create_view(env,stage,camera_factory=ProjectionCamera)
                try:
                    before=env._get_obs();q=env.robot.state.body_q.numpy().copy();view.capture()
                    np.testing.assert_array_equal(env.robot.state.body_q.numpy(),q)
                    for key,value in env._get_obs().items():np.testing.assert_array_equal(value,before[key])
                    self.assertIn(1,view.camera.objects.values())
                    if cls is ECMReach:
                        self.assertAlmostEqual(view.marker.GetRadiusAttr().Get(),.009)
                        np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
                    else:
                        self.assertFalse(hasattr(view,'marker'))
                        self.assertTrue(set(view.camera.objects.values()).issubset({0,1}))
                    old=view.camera;env.reset(seed=0);view.capture();self.assertTrue(old.closed)
                finally:view.close();env.close()
                self.assertFalse(stage.GetPrimAtPath(view.root))


if __name__=='__main__':unittest.main()

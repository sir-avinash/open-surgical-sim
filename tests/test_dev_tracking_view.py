"""Separate tracking visualization must not change source-stub observations."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.dev_ecm_static_track import DevStaticTrack
from surgical_sim.envs.dev_ecm_active_track import DevActiveTrack
from surgical_sim.rendering.factory import create_view
from tests.test_needle_rings_view import ProjectionCamera


class TrackingViewTests(unittest.TestCase):
    def test_observation_independence_and_reset(self):
        for cls in (DevStaticTrack,DevActiveTrack):
            with self.subTest(task=cls.__name__):
                env=cls(seed=0);stage=Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,"Z")
                view=create_view(env,stage,camera_factory=ProjectionCamera)
                try:
                    before=env._get_obs();before=before['observation'] if isinstance(before,dict) else before
                    q=env.robot.state.body_q.numpy().copy();view.capture()
                    after=env._get_obs();after=after['observation'] if isinstance(after,dict) else after
                    np.testing.assert_array_equal(before,after)
                    np.testing.assert_array_equal(env.robot.state.body_q.numpy(),q)
                    self.assertIsNone(env.camera);self.assertEqual(after[6],0)
                    self.assertEqual(set(view.camera.objects.values()),set(range(21)))
                    old=view.camera;env.reset(seed=0);view.capture();self.assertTrue(old.closed)
                finally:view.close();env.close()
                self.assertFalse(stage.GetPrimAtPath('/DevTrackingView'))


if __name__=='__main__':unittest.main()

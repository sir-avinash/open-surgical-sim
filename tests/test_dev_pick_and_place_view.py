"""CPU scene lifecycle with an independent Bullet camera reference."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs import make
from surgical_sim.rendering.factory import create_view
from tests.test_needle_rings_view import ProjectionCamera


class PickAndPlaceViewTests(unittest.TestCase):
    def test_exact_source_camera_ids_and_stationary_marker(self):
        env=make('PickAndPlaceRL-v0',source='dev',allow_experimental=True,seed=0)
        stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,'Z');view=None
        try:
            view=create_view(env,stage,camera_factory=ProjectionCamera)
            before=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(before,env.robot.state.body_q.numpy())
            self.assertEqual(set(view.camera.objects.values()),set(range(10)))
            # Source comments out the superclass goal-marker callback.
            for body in env.goal_bodies.values():np.testing.assert_array_equal(before[body,:3],[0,0,0])
            self.assertFalse(stage.GetPrimAtPath(view.root+'/Goal'))
            expected=np.array([[5.16191344e-8,-.499999961842,.866025381754,7.587530090362],
                [1.,0.,-5.96046417e-8,-5.39422034e-7],
                [2.98023217e-8,.866025381754,.499999961842,6.400000083709],[0,0,0,1]])
            np.testing.assert_allclose(np.asarray(view.camera.transform.Get()).T,expected,atol=1e-6,rtol=0)
            old=view.camera;env.reset(seed=1);view.capture()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
        finally:
            if view is not None:view.close()
            env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevPickAndPlace'))


if __name__=='__main__':unittest.main()

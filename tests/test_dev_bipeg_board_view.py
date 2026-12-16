"""CPU scene lifecycle with an independent Bullet camera reference."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs import make
from surgical_sim.rendering.factory import create_view
from tests.test_needle_rings_view import ProjectionCamera


class BiPegBoardViewTests(unittest.TestCase):
    def test_source_camera_ids_goal_and_reset(self):
        env=make('BiPegBoardRL-v0',source='dev',allow_experimental=True,seed=0)
        stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,'Z');view=None
        try:
            view=create_view(env,stage,camera_factory=ProjectionCamera)
            before=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(before,env.robot.state.body_q.numpy())
            self.assertEqual(set(view.camera.objects.values()),set(range(10)))
            for body in env.source_bodies[3].values():
                np.testing.assert_allclose(before[body,:3],env.goal,atol=1e-6)
            expected=np.array([[5.1619137e-8,-.500000013461,.866025411556,3.430607653826],
                [1.,0.,-5.96046448e-8,-2.53319726e-7],
                [2.98023232e-8,.866025411556,.500000013461,4.099999814842],[0,0,0,1]])
            np.testing.assert_allclose(np.asarray(view.camera.transform.Get()).T,expected,atol=1e-6,rtol=0)
            old=view.camera;env.reset(seed=1);view.capture()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
        finally:
            if view is not None:view.close()
            env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevBiPegBoard'))


if __name__=='__main__':unittest.main()

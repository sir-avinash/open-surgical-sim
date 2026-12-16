"""Main transfer scene IDs and renderer lifecycle, without image annotators."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs import make
from surgical_sim.rendering.factory import create_view
from tests.test_needle_rings_view import ProjectionCamera


class MainTransferViewTests(unittest.TestCase):
    def test_task_specific_ids_reset_and_capture(self):
        for task,count in (('PegTransfer-v0',9),('BiPegTransfer-v0',12),('NeedleRegrasp-v0',6)):
            with self.subTest(task=task):
                env=make(task,source='main',allow_experimental=True,seed=0)
                stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
                view=create_view(env,stage,camera_factory=ProjectionCamera)
                try:
                    q=env.robot.state.body_q.numpy().copy();view.capture()
                    np.testing.assert_array_equal(env.robot.state.body_q.numpy(),q)
                    self.assertTrue(set(range(1,count)).issubset(set(view.camera.objects.values())))
                    np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
                    old=view.camera;env.reset(seed=0);view.capture();self.assertTrue(old.closed)
                    self.assertIs(view.scene.model,env.robot.model)
                finally:view.close();env.close()
                self.assertFalse(stage.GetPrimAtPath('/MainPsmExternal'))


if __name__=='__main__':unittest.main()

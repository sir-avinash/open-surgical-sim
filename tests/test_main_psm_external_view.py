"""CPU USD lifecycle only; no Isaac image claim."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.needle_reach import NeedleReach
from surgical_sim.rendering.main_psm_external import MainPsmExternalView
from tests.test_needle_rings_view import ProjectionCamera


class MainPsmExternalViewTests(unittest.TestCase):
    def test_source_ids_and_reset_without_state_writes(self):
        env=NeedleReach(seed=0);stage=Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
        view=MainPsmExternalView(env,stage,camera_factory=ProjectionCamera)
        try:
            before=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertTrue({1,2,3,4,5}.issubset(set(view.camera.objects.values())))
            self.assertFalse(view.scene.unhandled_textures)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
            expected=np.array([[0.,-.5,np.sqrt(3)/2,3.2574029],[1.,0.,0.,0.],[0.,np.sqrt(3)/2,.5,3.9],[0.,0.,0.,1.]])
            np.testing.assert_allclose(np.array(view.camera.transform.Get()).T,expected,atol=5e-7,rtol=0)
            old=view.camera;env.reset(seed=1);view.capture()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
        finally:view.close();env.close()
        self.assertFalse(stage.GetPrimAtPath('/MainPsmExternal'))


if __name__=='__main__':unittest.main()

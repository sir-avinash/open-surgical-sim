"""CPU USD lifecycle only; no Isaac image claim."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.dev_bipeg_transfer import DevBiPegTransfer
from surgical_sim.rendering.dev_bipeg_transfer import DevBiPegTransferView
from tests.test_needle_rings_view import ProjectionCamera


class DevBiPegViewTests(unittest.TestCase):
    def test_source_ids_and_reset_without_state_writes(self):
        env=DevBiPegTransfer(seed=0);stage=Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
        view=DevBiPegTransferView(env,stage,camera_factory=ProjectionCamera)
        try:
            before=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertEqual(set(view.camera.objects.values()),set(range(13)))
            self.assertFalse(view.scene.unhandled_textures)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
            old=view.camera;env.reset(seed=1);view.capture()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal)
        finally:view.close();env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevBiPegTransfer'))


if __name__=='__main__':unittest.main()

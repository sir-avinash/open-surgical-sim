"""CPU USD/projection checks; no rendered-image claim."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.peg_board_full import BiPegBoardFullDof
from surgical_sim.rendering.peg_board_full import PegBoardFullView
from tests.test_needle_rings_view import ProjectionCamera


class PegBoardFullViewTests(unittest.TestCase):
    def test_geometry_source_ids_camera_motion_reset_and_close(self):
        env=BiPegBoardFullDof(target_index=3,max_episode_steps=1)
        stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
        view=PegBoardFullView(env,stage,camera_factory=ProjectionCamera)
        try:
            before=env.robot.state.body_q.numpy().copy();velocity=env.robot.state.body_qd.numpy().copy()
            self.assertEqual(view.capture(),{'projection_only':True})
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            np.testing.assert_array_equal(env.robot.state.body_qd.numpy(),velocity)
            self.assertEqual(env.elapsed_steps,0)
            self.assertTrue(({1,4,5}|set(range(6,52))).issubset(set(view.camera.objects.values())))
            camera=np.linalg.inv(view.camera.view)
            direction=env.robot.link_pose('ecm_tip_link')[:3]-env.robot.link_pose('ecm_end_link')[:3]
            np.testing.assert_allclose(-camera[:3,2],direction/np.linalg.norm(direction),atol=1e-6,rtol=0)
            env.command_ecm([.03,0,0])
            for _ in range(48):env.robot.step()
            state=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),state)
            self.assertGreater(np.linalg.norm(np.linalg.inv(view.camera.view)[:3,3]-camera[:3,3]),1e-4)
            old_camera=view.camera;old_model=env.robot.model
            env.reset();state=env.robot.state.body_q.numpy().copy();view.capture()
            self.assertTrue(old_camera.closed);self.assertIsNot(old_camera,view.camera)
            self.assertIsNot(old_model,env.robot.model);self.assertIs(view.scene.model,env.robot.model)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),state)
            np.testing.assert_allclose(np.linalg.inv(view.camera.view),camera,atol=1e-7,rtol=0)
            matrix=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath('/PegBoardFull/ECM')).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            np.testing.assert_allclose(matrix,np.linalg.inv(view.camera.view),atol=1e-12,rtol=0)
        finally:view.close();view.close();env.close()
        self.assertFalse(stage.GetPrimAtPath('/PegBoardFull'))
        with self.assertRaises(RuntimeError):view.capture()


if __name__=='__main__':unittest.main()

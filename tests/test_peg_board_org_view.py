"""CPU USD and camera-transform checks; no RGB/depth annotator claims."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.peg_board_org import PegBoard,PegBoardHaptic
from surgical_sim.rendering.peg_board_org import PegBoardOrgView
from tests.test_needle_rings_view import ProjectionCamera


class PegBoardOrgViewTests(unittest.TestCase):
    def test_both_variant_geometry_camera_motion_reset_and_close(self):
        for cls in (PegBoard,PegBoardHaptic):
            env=cls(target_index=3,max_episode_steps=1,**({'reader':lambda buffer:buffer.fill(0)} if cls is PegBoardHaptic else {}))
            stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
            view=PegBoardOrgView(env,stage,camera_factory=ProjectionCamera)
            try:
                before=env.robot.state.body_q.numpy().copy();velocities=env.robot.state.body_qd.numpy().copy()
                elapsed=env.elapsed_steps
                self.assertEqual(view.capture(),{'projection_only':True})
                np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
                np.testing.assert_array_equal(env.robot.state.body_qd.numpy(),velocities)
                self.assertEqual(env.elapsed_steps,elapsed)
                self.assertTrue(({1,4} | set(range(5,51))).issubset(set(view.camera.objects.values())))
                self.assertFalse(view.scene.unhandled_textures)
                initial_camera=np.linalg.inv(view.camera.view)
                forward=-initial_camera[:3,2]
                direction=env.robot.link_pose('ecm_tip_link')[:3]-env.robot.link_pose('ecm_end_link')[:3]
                np.testing.assert_allclose(forward,direction/np.linalg.norm(direction),atol=1e-6,rtol=0)
                env.command_ecm([.03,0,0])
                for _ in range(48):env.robot.step()
                moved=env.robot.state.body_q.numpy().copy();view.capture()
                np.testing.assert_array_equal(env.robot.state.body_q.numpy(),moved)
                self.assertGreater(np.linalg.norm(np.linalg.inv(view.camera.view)[:3,3]-initial_camera[:3,3]),1e-4)
                old_camera=view.camera;old_model=env.robot.model
                env.reset();reset_state=env.robot.state.body_q.numpy().copy();view.capture()
                self.assertTrue(old_camera.closed);self.assertIsNot(old_camera,view.camera)
                self.assertIsNot(old_model,env.robot.model);self.assertIs(view.scene.model,env.robot.model)
                np.testing.assert_array_equal(env.robot.state.body_q.numpy(),reset_state)
                np.testing.assert_allclose(np.linalg.inv(view.camera.view),initial_camera,atol=1e-7,rtol=0)
                matrix=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath('/PegBoardOrg/ECM')).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                np.testing.assert_allclose(matrix,np.linalg.inv(view.camera.view),atol=1e-12,rtol=0)
            finally:view.close();view.close();env.close()
            self.assertFalse(stage.GetPrimAtPath('/PegBoardOrg'))
            with self.assertRaises(RuntimeError):view.capture()


if __name__=='__main__':unittest.main()

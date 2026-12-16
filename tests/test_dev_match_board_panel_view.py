"""Real Newton/USD scene; camera projection boundary only is substituted."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs import make
from surgical_sim.rendering.factory import create_view,view_entry
from tests.test_needle_rings_view import ProjectionCamera


class PanelViewTests(unittest.TestCase):
    def test_camera_goal_mapping_and_reset(self):
        env=make('MatchBoardPanelRL-v0',source='dev',allow_experimental=True,seed=0)
        stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,'Z');view=None
        try:
            self.assertEqual(view_entry(env),'dev_match_board_panel:DevMatchBoardPanelView')
            view=create_view(env,stage,camera_factory=ProjectionCamera)
            before=env.robot.state.body_q.numpy().copy();view.capture()
            np.testing.assert_array_equal(before,env.robot.state.body_q.numpy())
            self.assertEqual(set(view.camera.objects.values()),set(range(6)))
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal[:3])
            for body in env.goal_bodies.values():
                prim=stage.GetPrimAtPath(f'{view.root}/body_{body}')
                if prim:self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(),'invisible')
            # Independently queried PyBullet 3.2.7 reference; source target,
            # distance=4.35, yaw=90, pitch=-32, roll=0, Z-up.
            expected=np.array([[-1.01676208e-7,-.529919270008,.848048096228,3.589009643799],
                [1.,0.,1.19894395e-7,.0750005223274],
                [-6.35343592e-8,.848048096228,.529919270008,3.955149308117],[0,0,0,1]])
            np.testing.assert_allclose(np.asarray(view.camera.transform.Get()).T,expected,atol=1e-6,rtol=0)
            old=view.camera;env.reset(seed=1);view.capture()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
            np.testing.assert_array_equal(view.marker_translation.Get(),env.goal[:3])
        finally:
            if view is not None:view.close()
            env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevMatchBoardPanel'))


if __name__=='__main__':unittest.main()

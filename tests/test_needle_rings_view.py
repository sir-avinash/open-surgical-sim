"""CPU USD/projection lifecycle checks; these do not exercise image annotators."""
import unittest
import numpy as np
from pxr import Usd,UsdGeom,Gf
from surgical_sim.envs.needle_rings import NeedleRings
from surgical_sim.rendering.factory import create_view
from surgical_sim.robots.ecm_camera import camera_matrices


class ProjectionCamera:
    def __init__(self,stage,path,width,height):
        self.width,self.height=width,height;self.objects={};self.closed=False;self.captures=0
        self.camera=UsdGeom.Camera.Define(stage,path);self.transform=self.camera.AddTransformOp()
    def register_object(self,prim,object_id):self.objects[str(prim.GetPath())]=object_id
    def set_pose(self,pose,tip):
        self.view,self.projection=camera_matrices(pose,tip,self.width,self.height)
        self.transform.Set(Gf.Matrix4d(np.linalg.inv(self.view).T.tolist()))
    def capture(self):self.captures+=1;return {'projection_only':True}
    def close(self):self.closed=True


class NeedleRingsViewTests(unittest.TestCase):
    def test_geometry_camera_sync_reset_and_close_without_stepping(self):
        env=NeedleRings();stage=Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
        view=create_view(env,stage,camera_factory=ProjectionCamera)
        try:
            before=env.robot.state.body_q.numpy().copy()
            self.assertEqual(view.capture(),{'projection_only':True})
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertIn(13,view.camera.objects.values())
            self.assertIn(5,view.camera.objects.values())
            matrix=np.array(view.camera.transform.Get())
            world=np.linalg.inv(view.camera.view)
            np.testing.assert_allclose(matrix,world.T,atol=1e-12)
            forward=world[:3,:3]@np.array([0,0,-1.])
            expected=env.robot.link_pose('ecm_tip_link')[:3]-env.robot.link_pose('ecm_end_link')[:3]
            np.testing.assert_allclose(forward,expected/np.linalg.norm(expected),atol=1e-6)
            old=view.camera;env.close();env.__init__();view.sync()
            self.assertTrue(old.closed);self.assertIsNot(old,view.camera)
            self.assertIs(view.scene.model,env.robot.model)
            self.assertFalse(view.scene.unhandled_textures)
        finally:view.close();env.close()
        view.close();self.assertFalse(stage.GetPrimAtPath('/NeedleRings'))
        with self.assertRaisesRegex(RuntimeError,'closed'):view.capture()


if __name__=='__main__':unittest.main()

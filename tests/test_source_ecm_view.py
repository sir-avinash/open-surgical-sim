"""Composite dimensions/order and source view reset with synthetic images."""
import unittest
import ast
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.ecm_reach import ECMReach
from surgical_sim.envs.ecm_misorient import MisOrient
from surgical_sim.rendering.source_ecm import SourceECMView,validate_source_layout
from tests.test_needle_rings_view import ProjectionCamera


class Camera(ProjectionCamera):
    def __init__(self,stage,path,width,height,**kwargs):
        super().__init__(stage,path,width,height);self.object_paths=self.objects
        self.value=7 if path.endswith('/External') else 13
    def capture(self):
        return {'rgb':np.full((self.height,self.width,3),self.value,np.uint8),
                'depth':np.full((self.height,self.width),self.value,np.float32),
                'mask':np.full((self.height,self.width),self.value,np.int32)}


class SourceViewTests(unittest.TestCase):
    def test_dimensions_order_and_reset(self):
        for cls,width in ((ECMReach,640),(MisOrient,1120)):
            env=cls(seed=0);stage=Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
            view=SourceECMView(env,stage,camera_factory=Camera)
            try:
                reference=np.array([[-.8660253429509558,-.250000087508797,.43301279007815935,1.0494229220256244],
                    [.5000001163179741,-.4330127900781593,.7499998641448092,1.1499995781820542],
                    [3.344523262732028e-8,.8660253429509557,.5000001163179741,1.4500000219743816],[0,0,0,1]])
                np.testing.assert_allclose(np.array(view.external.transform.Get()).T,reference,atol=5e-7,rtol=0)
                frame=view.capture();self.assertEqual(frame['rgb'].shape,(480,width,3))
                for value in frame.values():
                    self.assertTrue((value[:,:640]==7).all())
                    if width>640:self.assertTrue((value[:,640:]==13).all())
                old=view.external;env.reset(seed=0);view.capture();self.assertTrue(old.closed)
                self.assertIsNot(view.external,old)
            finally:view.close();env.close()
            self.assertFalse(stage.GetPrimAtPath(view.root))
            view.close()
            with self.assertRaises(RuntimeError):view.capture()


    def test_dev_layout_is_not_silently_substituted(self):
        cls=type('DevMisOrient',(),{'__module__':'surgical_sim.envs.dev_ecm_misorient'})
        with self.assertRaises(NotImplementedError):validate_source_layout(cls())


if __name__=='__main__':unittest.main()

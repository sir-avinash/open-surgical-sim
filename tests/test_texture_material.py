from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from PIL import Image
from pxr import Usd,UsdGeom,UsdShade,Sdf
from surgical_sim.rendering.texture_material import bind_texture,texture_file


class TextureMaterialTests(unittest.TestCase):
    def test_pixel_orientation_alpha_uv_and_shader_binding(self):
        pixels=np.array([[[255,0,0,255],[0,255,0,128]],[[0,0,255,0],[255,255,0,255]]],dtype=np.uint8)
        stage=Usd.Stage.CreateInMemory();mesh=UsdGeom.Mesh.Define(stage,'/Mesh')
        uvs=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex')
        uvs.Set([(0,0),(1,0),(0,1),(1,1)])
        with tempfile.TemporaryDirectory() as directory:
            source=SimpleNamespace(texture=pixels,roughness=0.,metallic=.1)
            path=bind_texture(stage,mesh,source,[.8,.7,.6],.5,material_path='/Material',cache_dir=directory)
            np.testing.assert_array_equal(np.asarray(Image.open(path)),pixels)
            self.assertEqual(texture_file(pixels.copy(),directory),path)
            material,_=UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            self.assertEqual(str(material.GetPath()),'/Material')
            shader=UsdShade.Shader.Get(stage,'/Material/Image')
            self.assertEqual(shader.GetInput('file').Get().path,str(path))
            self.assertEqual(shader.GetInput('sourceColorSpace').Get(),'sRGB')
            np.testing.assert_allclose(shader.GetInput('scale').Get(),[.8,.7,.6,.5])
            self.assertTrue(shader.GetInput('st').HasConnectedSource())
            surface=UsdShade.Shader.Get(stage,'/Material/Surface')
            self.assertEqual(surface.GetInput('roughness').Get(),0.)
            for name in ('diffuseColor','opacity'):self.assertTrue(surface.GetInput(name).HasConnectedSource())
            self.assertEqual(list(uvs.Get()),[(0,0),(1,0),(0,1),(1,1)])

    def test_local_file_and_unsupported_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path=texture_file(np.ones((2,2,3),dtype=float),directory)
            self.assertEqual(texture_file(str(path),directory),path)
            for bad in (np.zeros((2,2)),np.full((2,2,4),np.nan),np.full((2,2,3),2.),Path(directory)/'missing.png'):
                self.assertIsNone(texture_file(bad,directory))
            stage=Usd.Stage.CreateInMemory();mesh=UsdGeom.Mesh.Define(stage,'/Mesh')
            self.assertIsNone(bind_texture(stage,mesh,SimpleNamespace(texture=path),[1,1,1],1,material_path='/Material',cache_dir=directory))
            self.assertFalse(stage.GetPrimAtPath('/Material'))


if __name__=='__main__':unittest.main()

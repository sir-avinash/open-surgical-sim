"""Dev reach ECM view with the source's noncolliding translucent goal marker."""
import xml.etree.ElementTree as ET
from surgical_sim.assets import asset_path
from .needle_rings import NeedleRingsView


class DevNeedleReachView(NeedleRingsView):
    MARKER_SCALE=1.
    MARKER_SOURCE_ID=3

    def __init__(self,env,stage,*,root='/DevNeedleReach',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

    def _build(self):
        from pxr import UsdGeom,UsdShade,Sdf
        super()._build()
        try:
            source=ET.parse(asset_path('sphere/sphere.urdf',self.env.ASSET_SOURCE)).getroot()
            radius=float(source.find('link/visual/geometry/sphere').get('radius'))*self.env.SCALING*self.MARKER_SCALE
            rgba=tuple(map(float,source.find('material/color').get('rgba').split()))
            self.marker=UsdGeom.Sphere.Define(self.stage,self.root+'/Goal')
            self.marker.CreateRadiusAttr(radius)
            self.marker.CreateDisplayColorAttr([rgba[:3]])
            self.marker.CreateDisplayOpacityAttr([rgba[3]])
            material_path=self.root+'/GoalMaterial'
            material=UsdShade.Material.Define(self.stage,material_path)
            surface=UsdShade.Shader.Define(self.stage,material_path+'/Surface')
            surface.CreateIdAttr('UsdPreviewSurface')
            surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(rgba[:3])
            surface.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(rgba[3])
            surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.5)
            surface.CreateOutput('surface',Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
            UsdShade.MaterialBindingAPI.Apply(self.marker.GetPrim()).Bind(material)
            self.marker_translation=self.marker.AddTranslateOp()
            self.camera.register_object(self.marker.GetPrim(),self.MARKER_SOURCE_ID)
        except Exception:
            self.camera.close();self.camera=None;self.scene.close();self.scene=None
            raise

    def sync(self):
        from pxr import Gf
        super().sync()
        # The source sphere has zero mass and no collision shape. Keep its
        # visualization outside Newton so setting a goal never changes physics.
        self.marker_translation.Set(Gf.Vec3d(*map(float,self.env.goal)))

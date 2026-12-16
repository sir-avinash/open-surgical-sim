"""Author local Newton diffuse textures as USD Preview Surface materials."""
import hashlib
import os
from pathlib import Path
import tempfile
import numpy as np


def texture_file(texture,cache_dir):
    """Preserve local images or serialize in-memory pixels without orientation edits."""
    if isinstance(texture,(str,os.PathLike)):
        path=Path(texture).expanduser()
        return path.resolve() if path.is_file() else None
    pixels=np.asarray(texture)
    if pixels.ndim!=3 or pixels.shape[2] not in (3,4) or not all(pixels.shape[:2]):return None
    if pixels.dtype!=np.uint8:
        if not np.issubdtype(pixels.dtype,np.floating) or not np.isfinite(pixels).all() or pixels.min()<0 or pixels.max()>1:return None
        pixels=np.rint(pixels*255).astype(np.uint8)
    pixels=np.ascontiguousarray(pixels)
    digest=hashlib.sha256(str(pixels.shape).encode()+pixels.tobytes()).hexdigest()
    cache_dir=Path(cache_dir);cache_dir.mkdir(parents=True,exist_ok=True)
    path=cache_dir/(digest+'.png')
    if not path.exists():
        from PIL import Image
        with tempfile.NamedTemporaryFile(dir=cache_dir,suffix='.png',delete=False) as temp:temporary=Path(temp.name)
        try:Image.fromarray(pixels).save(temporary);os.replace(temporary,path)
        finally:temporary.unlink(missing_ok=True)
    return path.resolve()


def bind_texture(stage,mesh,source,color,opacity,*,material_path,cache_dir):
    from pxr import UsdShade,Sdf,UsdGeom
    uv=UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
    if not uv or not uv.HasValue():return None
    path=texture_file(source.texture,cache_dir)
    if path is None:return None
    material=UsdShade.Material.Define(stage,material_path)
    surface=UsdShade.Shader.Define(stage,material_path+'/Surface');surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(.5 if getattr(source,'roughness',None) is None else source.roughness))
    surface.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(0. if getattr(source,'metallic',None) is None else source.metallic))
    uv_reader=UsdShade.Shader.Define(stage,material_path+'/UV');uv_reader.CreateIdAttr('UsdPrimvarReader_float2')
    uv_reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    uv_reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    image=UsdShade.Shader.Define(stage,material_path+'/Image');image.CreateIdAttr('UsdUVTexture')
    image.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
    image.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    image.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    image.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    image.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set((*map(float,color),float(opacity)))
    image.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv_reader.ConnectableAPI(),'result')
    image.CreateOutput('rgb',Sdf.ValueTypeNames.Float3);image.CreateOutput('a',Sdf.ValueTypeNames.Float)
    surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(),'rgb')
    surface.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(image.ConnectableAPI(),'a')
    surface.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return path


def bind_color(stage,mesh,color,opacity,*,material_path):
    """Bind explicit RGBA for untextured translucent geometry in Isaac RTX."""
    from pxr import UsdShade,Sdf
    material=UsdShade.Material.Define(stage,material_path)
    surface=UsdShade.Shader.Define(stage,material_path+'/Surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(tuple(map(float,color)))
    surface.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(float(opacity))
    surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.5)
    surface.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return material

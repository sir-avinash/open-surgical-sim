"""Preserve URDF primitive RGBA omitted by Newton 1.2.1's importer."""
import xml.etree.ElementTree as ET
import numpy as np
import newton
import warp as wp


def apply_primitive_materials(builder, path, first_body=0):
    root=ET.parse(path).getroot()
    materials={m.get('name'):m for m in root.findall('material')}
    kinds={'sphere':newton.GeoType.SPHERE,'box':newton.GeoType.BOX,
           'cylinder':newton.GeoType.CYLINDER,'capsule':newton.GeoType.CAPSULE}
    opacity=getattr(builder,'surrol_shape_opacity',{})
    links={link.get('name'):link for link in root.findall('link')}
    for body in range(first_body,builder.body_count):
        link=links.get(builder.body_label[body].split('/')[-1])
        if link is None:continue
        shapes=[i for i,b in enumerate(builder.shape_body) if b==body
                and builder.shape_flags[i]&newton.ShapeFlags.VISIBLE
                and builder.shape_type[i] in kinds.values()]
        visuals=[v for v in link.findall('visual') if v.find('geometry') is not None
                 and any(v.find('geometry/'+kind) is not None for kind in kinds)]
        if len(shapes)!=len(visuals):raise ValueError(f'Primitive visual mapping mismatch: {path}: {link.get("name")}')
        for index,visual in zip(shapes,visuals):
            kind=next(k for k in kinds if visual.find('geometry/'+k) is not None)
            if builder.shape_type[index]!=kinds[kind]:raise ValueError('Primitive visual ordering mismatch')
            material=visual.find('material')
            if material is None:continue
            color=material.find('color')
            if color is None and material.get('name') in materials:
                color=materials[material.get('name')].find('color')
            if color is None:continue
            rgba=np.fromstring(color.get('rgba',''),sep=' ')
            if rgba.shape!=(4,) or not np.isfinite(rgba).all() or np.any((rgba<0)|(rgba>1)):
                raise ValueError(f'Invalid primitive RGBA: {path}')
            builder.shape_color[index]=wp.vec3(rgba[:3])
            opacity[index]=float(rgba[3])
    builder.surrol_shape_opacity=opacity

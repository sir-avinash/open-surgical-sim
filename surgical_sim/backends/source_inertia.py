"""Bullet URDF compound-AABB inertia policy, without a Bullet dependency.

SurRoL loads without URDF_USE_INERTIA_FROM_FILE. Bullet estimates inertia from
collision bounds even if an authored tensor exists. This reproduces that
approximation, not a volume-integrated physical inertia.
Raw mesh extrema are retained; Bullet hull optimization produces up to 0.0281%
component error on the validated PSM/ECM/needle assets at scales 1 and 5.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .urdf_assets import origin_matrix, obj_parts, root_inertial_frame, _root_link

MARGIN = .001  # Bullet URDF importer default, in world meters (not scaled).


def _bounds(geometry, directory, scale):
    shape=next(iter(geometry));kind=shape.tag
    if kind=='box':
        half=np.fromstring(shape.get('size'),sep=' ')*scale/2
        return -half,half
    if kind=='sphere':
        half=np.full(3,float(shape.get('radius'))*scale)
        return -half,half
    if kind=='cylinder':
        half=np.array([float(shape.get('radius'))]*2+[float(shape.get('length'))/2])*scale
        # Default URDF cylinder is a 32-sided convex hull, whose extrema
        # include all coordinate axes. Cached hull AABB adds two margins.
        half+=2*MARGIN
        return -half,half
    if kind=='mesh':
        path=(directory/shape.get('filename')).resolve()
        mesh_scale=np.fromstring(shape.get('scale','1 1 1'),sep=' ')*scale
        if path.suffix.lower()=='.obj':
            vertices=np.concatenate([v for _,v,_ in obj_parts(path)])
            # OBJ hulls are children of an additional compound shape.
            padding=3*MARGIN
        elif path.suffix.lower()=='.stl':
            import trimesh
            vertices=np.asarray(trimesh.load(path,force='mesh',process=False).vertices)
            padding=2*MARGIN
        else:raise ValueError(f'Unsupported source inertia mesh: {path}')
        vertices=vertices*mesh_scale
        return vertices.min(axis=0)-padding,vertices.max(axis=0)+padding
    raise ValueError(f'Unsupported source inertia geometry: {kind}')


def source_link_inertias(path,scale=1.):
    """Return tensors in each authored link frame; preserve mass/COM separately."""
    if not np.isfinite(scale) or scale<=0:raise ValueError('scale must be positive')
    path=Path(path);result={}
    for link in ET.parse(path).findall('link'):
        mass_element=link.find('inertial/mass')
        mass=float(mass_element.get('value')) if mass_element is not None else 1.
        C=origin_matrix(link.find('inertial/origin'));C[:3,3]*=scale
        bounds=[]
        for collision in link.findall('collision'):
            lo,hi=_bounds(collision.find('geometry'),path.parent,scale)
            T=origin_matrix(collision.find('origin'));T[:3,3]*=scale
            T=np.linalg.inv(C)@T
            center=T[:3,:3]@((lo+hi)/2)+T[:3,3]
            half=np.abs(T[:3,:3])@((hi-lo)/2)
            bounds.append((center-half,center+half))
        # The link compound adds its own margin, including on empty links.
        lengths=(np.max([hi for _,hi in bounds],axis=0)-np.min([lo for lo,_ in bounds],axis=0)
                 if bounds else np.zeros(3))+2*MARGIN
        squared=lengths**2
        diagonal=mass/12*(squared.sum()-squared)
        result[link.get('name')]=C[:3,:3]@np.diag(diagonal)@C[:3,:3].T
    return result


def apply_source_inertias(builder,path,*,scale=1.,first_body=0,rebase_root=False):
    """Apply to this import's bodies using the original source URDF.

For a COM-normalized floating import, set rebase_root=True. Fixed and
massless bodies retain zero inertia. No runtime geometry/contact settings change.
"""
    import warp as wp
    from .source_contact_threshold import source_link_contact_thresholds
    tensors=source_link_inertias(path,scale)
    thresholds=source_link_contact_thresholds(path,scale)
    if not hasattr(builder,'source_contact_thresholds'):builder.source_contact_thresholds={}
    for i in range(first_body,builder.body_count):
        name=builder.body_label[i].split('/')[-1]
        if name in thresholds:builder.source_contact_thresholds[i]=thresholds[name]
    if rebase_root:
        root=_root_link(ET.parse(path)).get('name')
        R=root_inertial_frame(path)[:3,:3]
        tensors[root]=R.T@tensors[root]@R
    changed=[]
    for i in range(first_body,builder.body_count):
        name=builder.body_label[i].split('/')[-1]
        if name not in tensors or builder.body_mass[i]<=0:continue
        tensor=tensors[name]
        builder.body_inertia[i]=wp.mat33(tensor)
        builder.body_inv_inertia[i]=wp.mat33(np.linalg.inv(tensor))
        changed.append(i)
    return changed

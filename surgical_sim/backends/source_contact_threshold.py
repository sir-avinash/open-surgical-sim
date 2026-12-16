"""Source compound-AABB contact breaking thresholds (Bullet 3.2.7 policy)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .source_inertia import _bounds,MARGIN
from .urdf_assets import origin_matrix


def source_link_contact_thresholds(path,scale=1.):
    if not np.isfinite(scale) or scale<=0:raise ValueError('Expected positive scale')
    path=Path(path);result={}
    for link in ET.parse(path).findall('link'):
        C=origin_matrix(link.find('inertial/origin'));C[:3,3]*=scale;bounds=[];transforms=[]
        for collision in link.findall('collision'):
            low,high=_bounds(collision.find('geometry'),path.parent,scale)
            T=origin_matrix(collision.find('origin'));T[:3,3]*=scale;T=np.linalg.inv(C)@T
            transforms.append(T)
            center=T[:3,:3]@((low+high)*.5)+T[:3,3]
            half=np.abs(T[:3,:3])@((high-low)*.5);bounds.append((center-half,center+half))
        if not bounds:continue
        # URDF2Bullet unwraps a single child with an identity local transform.
        padding=0. if len(bounds)==1 and np.array_equal(transforms[0],np.eye(4)) else MARGIN
        low=np.min([a for a,_ in bounds],axis=0)-padding
        high=np.max([b for _,b in bounds],axis=0)+padding
        # btCollisionDispatcher uses min(bodyA, bodyB), with each threshold
        # equal to 0.02 * (AABB bounding-sphere radius + center norm).
        result[link.get('name')]=float(.02*(np.linalg.norm((high-low)*.5)+np.linalg.norm((high+low)*.5)))
    return result

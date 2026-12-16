"""Experimental persistent contact witnesses, ported from Bullet 3.2.7.

Altered Python implementation; original license: licenses/bullet-zlib.txt.
Preserves four-point selection, nearest-A replacement, lifetime and separation/
tangent pruning. It does not implement friction anchors or solver warm starts.
"""
from dataclasses import dataclass,field
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Witness:
    local_a: np.ndarray
    local_b: np.ndarray
    normal_on_b: np.ndarray
    distance: float
    lifetime: int=0
    world_a: np.ndarray=field(default_factory=lambda:np.zeros(3))
    world_b: np.ndarray=field(default_factory=lambda:np.zeros(3))


class ContactManifold:
    def __init__(self,threshold):
        if not np.isfinite(threshold) or threshold<=0:raise ValueError('Expected positive contact threshold')
        self.threshold=float(threshold);self.points=[]

    def add(self,local_a,local_b,normal_on_b,distance):
        vectors=[np.asarray(v,dtype=float).copy() for v in (local_a,local_b,normal_on_b)]
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in vectors) or not np.isfinite(distance):
            raise ValueError('Invalid contact witness')
        if not np.isclose(np.linalg.norm(vectors[2]),1.,atol=1e-8,rtol=0.):raise ValueError('Expected unit contact normal')
        if distance>self.threshold:return None
        point=Witness(*vectors,float(distance))
        nearest=-1;best=self.threshold**2
        for i,old in enumerate(self.points):
            delta=old.local_a-point.local_a;squared=float(delta@delta)
            if squared<best:nearest=i;best=squared
        if nearest>=0:
            point.lifetime=self.points[nearest].lifetime
            self.points[nearest]=point
            return nearest
        if len(self.points)<4:
            self.points.append(point);return len(self.points)-1
        deepest=-1;depth=point.distance
        for i,old in enumerate(self.points):
            if old.distance<depth:deepest=i;depth=old.distance
        scores=np.zeros(4)
        for i,(anchor,first,second) in enumerate(((1,3,2),(0,3,2),(0,3,1),(0,2,1))):
            if i!=deepest:
                cross=np.cross(point.local_a-self.points[anchor].local_a,
                    self.points[first].local_a-self.points[second].local_a)
                scores[i]=cross@cross
        index=int(np.argmax(scores));self.points[index]=point
        return index

    def refresh(self,pose_a,pose_b):
        poses=[np.asarray(p,dtype=float) for p in (pose_a,pose_b)]
        if any(p.shape!=(7,) or not np.isfinite(p).all() or not np.isclose(np.linalg.norm(p[3:]),1.,atol=1e-8,rtol=0.) for p in poses):
            raise ValueError('Expected finite rigid transforms')
        a,b=poses;ra,rb=Rotation.from_quat(a[3:]),Rotation.from_quat(b[3:])
        for point in self.points:
            point.world_a=a[:3]+ra.apply(point.local_a);point.world_b=b[:3]+rb.apply(point.local_b)
            point.distance=float((point.world_a-point.world_b)@point.normal_on_b);point.lifetime+=1
        for i in range(len(self.points)-1,-1,-1):
            point=self.points[i]
            drift=point.world_b-point.world_a+point.normal_on_b*point.distance
            if point.distance>self.threshold or drift@drift>self.threshold**2:
                self.points[i]=self.points[-1];self.points.pop()

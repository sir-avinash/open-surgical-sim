"""Source ECM OpenGL projection geometry; no image renderer dependency."""
import numpy as np
from scipy.spatial.transform import Rotation


def camera_matrices(eef_pose, tip_position, width=256, height=256):
    if width<=0 or height<=0:raise ValueError('Image dimensions must be positive')
    eye=np.asarray(eef_pose[:3],float)
    forward=np.asarray(tip_position,float)-eye
    if np.linalg.norm(forward)<1e-12:raise ValueError('Camera target coincides with eye')
    forward/=np.linalg.norm(forward)
    up=Rotation.from_quat(eef_pose[3:]).as_matrix()[:,0]
    right=np.cross(forward,up)
    if np.linalg.norm(right)<1e-12:raise ValueError('Camera up is parallel to viewing axis')
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    view=np.eye(4);view[:3,:3]=np.array([right,up,-forward]);view[:3,3]=-view[:3,:3]@eye
    near,far=.01,10.
    focal=1/np.tan(np.deg2rad(60)/2)
    projection=np.zeros((4,4))
    projection[0,0]=focal/(width/height);projection[1,1]=focal
    projection[2,2]=(far+near)/(near-far);projection[2,3]=2*far*near/(near-far)
    projection[3,2]=-1
    return view,projection


def centroid_projection(position, view, projection):
    position=np.asarray(position,float)
    if position.shape==(3,):position=np.r_[position,1.]
    if position.shape!=(4,) or not np.isfinite(position).all():raise ValueError('Expected finite 3D or homogeneous point')
    clip=projection@view@position
    if abs(clip[3])<1e-12:raise ValueError('Point lies on camera projection plane')
    return clip[:2]/clip[3]*[1,-1]

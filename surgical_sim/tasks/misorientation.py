"""SurRoL main MisOrient projection metric (MIT).

Preserves the source width-based intrinsics, float32 image points, U @ V.T
(where NumPy returns Vh), and signed arcsine. Do not substitute a roll angle
or conventional polar decomposition: those define a different task.
"""
import numpy as np


def intrinsic_matrix(width, height, fov):
    focal=(width/2)/np.tan(fov/2)
    return np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1.]])


def misorientation(tip_world, tip_world0):
    tip_world=np.asarray(tip_world,float)
    tip_world0=np.asarray(tip_world0,float)
    axis=tip_world[:3,2];position=tip_world[:3,3]
    intersection=position-position[2]/axis[2]*axis
    points=np.array([np.r_[intersection,1],np.r_[intersection+[.1,0,0],1],
                     np.r_[intersection+[0,.1,0],1]]).T

    def image_axes(pose,width,height,fov):
        projected=intrinsic_matrix(width,height,fov)@np.linalg.inv(pose)[:3,:]@points
        image=np.array([width,height])[:,None]-projected[:2]/projected[2]
        return np.array([[256.,256.],256.+image[:,1]-image[:,0],
                         256.+image[:,2]-image[:,0]],dtype=np.float32)

    current=image_axes(tip_world,512,512,np.deg2rad(60))
    reference=image_axes(tip_world0,1920,1080,np.deg2rad(120))
    # Equivalent to cv2.getAffineTransform's double-precision linear solve,
    # retaining the source's float32 input rounding without a CV runtime import.
    matrix=np.linalg.solve(np.c_[current.astype(float),np.ones(3)],reference.astype(float)).T
    u,_,v=np.linalg.svd(matrix[:2,:2])
    rotation=u@v.T
    return np.array([-np.arcsin(rotation[1,0])])

"""SurRoL main ECM modified-DH kinematics and camera-velocity controller (MIT)."""
import numpy as np
from scipy.spatial.transform import Rotation


def dh_kinematics(q):
    """Return source DH tool pose and geometric base-frame Jacobian (linear first)."""
    q=np.asarray(q,float)
    if q.shape!=(4,) or not np.isfinite(q).all():raise ValueError('Expected four finite ECM coordinates')
    alpha=[np.pi/2,-np.pi/2,np.pi/2,0]
    offsets=[np.pi/2,-np.pi/2,0,0]
    distances=[0,0,-.3822,.3829]
    pose=np.eye(4);axes=[];origins=[]
    for i in range(4):
        fixed=np.eye(4);fixed[:3,:3]=Rotation.from_euler('x',alpha[i]).as_matrix()
        pose=pose@fixed
        axes.append(pose[:3,2].copy());origins.append(pose[:3,3].copy())
        motion=np.eye(4)
        motion[:3,:3]=Rotation.from_euler('z',offsets[i]+(q[i] if i!=2 else 0)).as_matrix()
        motion[2,3]=distances[i]+(q[i] if i==2 else 0)
        pose=pose@motion
    jac=np.zeros((6,4))
    for i in range(4):
        if i==2:jac[:3,i]=axes[i]
        else:
            jac[:3,i]=np.cross(axes[i],pose[:3,3]-origins[i])
            jac[3:,i]=axes[i]
    return pose,jac


class CameraVelocityController:
    """Original cVc_to_dq law; preserve arctan ratio and source pseudoinverses."""
    def __init__(self, initial_tool_pose, initial_tip_pose):
        self.initial_camera_rotation=np.asarray(initial_tip_pose)[:3,:3].copy()
        self.tool_camera_rotation=np.asarray(initial_tool_pose)[:3,:3].T@self.initial_camera_rotation
        self.tip_offset=float(np.linalg.norm(np.asarray(initial_tool_pose)[:3,3]-np.asarray(initial_tip_pose)[:3,3]))
        self.homo_delta=np.zeros((2,1))
        self.wz=0.

    def velocity_to_joints(self, velocity, q, camera_rotation):
        velocity=np.asarray(velocity,float)
        if velocity.size!=3 or not np.isfinite(velocity).all():raise ValueError('Expected finite camera velocity with three components')
        velocity=velocity.reshape(3,1).copy()
        if np.abs(velocity).max()>.01:velocity=velocity/np.abs(velocity).max()*.01
        pose,jac=dh_kinematics(q)
        r1,r2=self.initial_camera_rotation,np.asarray(camera_rotation)
        x=r1[0,0]*r2[1,0]-r1[1,0]*r2[0,0]+r1[0,1]*r2[1,1]-r1[1,1]*r2[0,1]
        y=r1[0,0]*r2[1,1]-r1[1,0]*r2[0,1]-r1[0,1]*r2[1,0]+r1[1,1]*r2[0,0]
        self.wz=25*np.arctan(x/y)*np.exp(-.1*np.linalg.norm(self.homo_delta))
        d=self.tip_offset
        jd=self.tool_camera_rotation@np.array([[0,0,d,0],[0,-d,0,0],[1,0,0,0]])
        je=self.tool_camera_rotation@np.array([[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        inv=np.linalg.pinv(jd)
        e4=inv@velocity+(np.eye(4)-inv@jd)@np.linalg.pinv(je)@np.array([[0],[0],[self.wz]])
        ev=np.zeros((6,1));ev[2:6]=e4
        transform=np.zeros((6,6));transform[:3,:3]=-pose[:3,:3];transform[3:,3:]=-pose[:3,:3]
        return (np.linalg.pinv(jac)@transform@ev).ravel()

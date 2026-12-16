"""Source-compatible rotation observations, without a Bullet dependency."""
import math
import numpy as np


def bullet_euler(quaternion):
    """Match PyBullet getEulerFromQuaternion, including its singularity band.

    Bullet uses abs(sin(pitch)) >= .99999, sets roll to zero and preserves
    its unwrapped yaw branch there. Do not normalize the supplied quaternion:
    the source consumes the simulator's float values directly.
    Reference: bulletphysics/bullet3 examples/pybullet/pybullet.c.
    """
    q=np.asarray(quaternion,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all():raise ValueError('Expected finite quaternion (x,y,z,w)')
    x,y,z,w=map(float,q)
    sine=2*(w*y-x*z)
    if sine<=-.99999:return np.array([0.,-math.pi/2,2*math.atan2(x,-y)])
    if sine>=.99999:return np.array([0.,math.pi/2,2*math.atan2(-x,y)])
    return np.array([math.atan2(2*(y*z+w*x),w*w-x*x-y*y+z*z),
        math.asin(sine),math.atan2(2*(x*y+w*z),w*w+x*x-y*y-z*z)])

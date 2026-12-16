"""Moving, force-capped world constraint built on the validated attachment rows."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .bounded_weld import BoundedWeld


class WorldTarget(BoundedWeld):
    def __init__(self, robot, fixed_parent, child, position, max_force=500.):
        position=np.asarray(position,float)
        if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('Expected finite target position')
        super().__init__(robot,fixed_parent,child,max_force=max_force)
        jac=np.zeros((3,self.model.nv));rot=np.zeros_like(jac)
        mujoco.mj_jac(self.model,self.data,jac,rot,self.data.xipos[self.native_parent],self.native_parent)
        if np.any(jac) or np.any(rot):
            self.release()
            raise ValueError('World target requires a fixed parent body')
        self.set_target(position)

    def set_target(self, position, orientation=(0,0,0,1), max_force=None):
        position=np.asarray(position,float)
        if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('Expected finite target position')
        rotation=Rotation.from_quat(orientation)
        if max_force is not None and (not np.isfinite(max_force) or max_force<0):raise ValueError('Invalid force cap')
        self._synchronize()
        parent_rotation=Rotation.from_matrix(self.data.xmat[self.native_parent].reshape(3,3))
        self.offset=parent_rotation.inv().apply(position-self.data.xipos[self.native_parent])
        self.relative_rotation=parent_rotation.inv()*rotation
        if max_force is not None:self.max_force=float(max_force)

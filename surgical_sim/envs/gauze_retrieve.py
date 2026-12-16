"""Experimental original SurRoL GauzeRetrieve (rigid gauze, not cloth).

Source: main a903fa6, MIT. Physical jaw contact precedes capped stabilization.
"""
import numpy as np
from .needle_pick import NeedlePick
from surgical_sim.backends.coupled_motor import CoupledContactMotor


class GauzeRetrieve(NeedlePick):
    OBJECT_URDF='gauze/gauze.urdf'
    OBJECT_NATIVE='sphere_baseLink'
    TRAY_URDF='tray/tray.urdf'
    TRAY_POSITION=(.55,0,.6781)
    TRAY_COLOR=(225/255,225/255,225/255)
    WAYPOINT_BODY='baseLink'
    STABILIZATION_LIFT=.0025
    lock_yaw=True

    def __init__(self,seed=None,attachment='bounded',controller_factory=CoupledContactMotor):
        super().__init__(seed=seed,attachment=attachment,controller_factory=controller_factory)

    def _sample_object_pose(self):
        w=self.workspace_limits1
        return np.array([w[0].mean()+(self.rng.rand()-.5)*.1,
                         w[1].mean()+(self.rng.rand()-.5)*.1,w[2,0]+.01]),np.array([0.,0.,0.,1.])

    def _sample_goal(self):
        w=self.workspace_limits1
        return np.array([w[0].mean()+.02*self.rng.randn()*self.SCALING,
                         w[1].mean()+.02*self.rng.randn()*self.SCALING,w[2,1]-.03*self.SCALING])

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        x,y,z=self._waypoint_pose()[:3];s=self.SCALING
        self._waypoints=[np.array([x,y,z+(-.0007+.0102+.005)*s,0.,.5]),
                         np.array([x,y,z+(-.0007+.0102)*s,0.,.5]),
                         np.array([x,y,z+(-.0007+.0102)*s,0.,-.5]),
                         np.array([x,y,z+(-.0007+.0102+.005)*s,0.,-.5]),
                         np.r_[self.goal[:2],self.goal[2]+.0102*s,0.,-.5]]

    def get_oracle_action(self,obs):
        action=np.array([0.,0.,0.,0.,-.5])
        for i,waypoint in enumerate(self._waypoints):
            if waypoint is None:continue
            delta=(waypoint[:3]-obs['observation'][:3])/.01/self.SCALING
            if np.abs(delta).max()>1:delta/=np.abs(delta).max()
            delta*=.6
            action=np.r_[delta,0.,waypoint[4]]
            if np.linalg.norm(delta)*.01/.6<1e-4:self._waypoints[i]=None
            break
        return action

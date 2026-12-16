"""Experimental Dev NeedlePickRL candidate with fixed source needle and goal.

Physical two-jaw activation and five-millimetre lift precede bounded
stabilization. Contact/trajectory equivalence remains unverified.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .dev_psm_rl import DevPsmRLMixin
from .needle_pick import NeedlePick
from surgical_sim.backends.source_needle import source_needle_motor


class DevNeedlePick(DevPsmRLMixin,NeedlePick):
    ASSET_SOURCE='dev'
    TRAY_FLOATING=True

    def __init__(self,seed=None,attachment='bounded',controller_factory=source_needle_motor):
        super().__init__(seed=seed,attachment=attachment,controller_factory=controller_factory)

    def _sample_object_pose(self):
        w=self.workspace_limits1
        return np.array([w[0].mean(),w[1].mean(),w[2,0]+.01]),Rotation.from_euler('z',.1*np.pi).as_quat()

    def _sample_goal(self):
        # Source computes then overwrites a randomized goal. Preserve its RNG
        # consumption even though the final goal is deterministic.
        self.rng.randn();self.rng.randn()
        w=self.workspace_limits1
        return np.array([w[0].mean(),w[1].mean(),w[2,1]-.04*self.SCALING])

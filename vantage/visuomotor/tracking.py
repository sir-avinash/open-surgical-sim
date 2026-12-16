"""Needle-in-gripper state: one rigid transform per holding tool, solved jointly over the views gathered so far
and carried by the robot's kinematics when the needle is occluded or seen edge-on."""
import numpy as np
from scipy.spatial.transform import Rotation

from . import perception as V

PRIOR_POS, PRIOR_ROT = .006, np.radians(8.)     # trust in the pre-grasp estimate carried through the jaw closure
MAX_LOOKS = 4


def compose(eef, rel):
    """World needle pose from a tool-yaw-link pose [x,y,z,q] and the needle-in-gripper transform (p, R)."""
    Re = Rotation.from_quat(eef[3:])
    return np.asarray(eef[:3], float) + Re.apply(rel[0]), Re * rel[1]


def relative(eef, c, R):
    Re = Rotation.from_quat(eef[3:])
    return Re.inv().apply(np.asarray(c) - eef[:3]), Re.inv() * R


class HeldNeedle:
    def __init__(self, cams, arm, eef, c, R, *, sigma_pos=PRIOR_POS, sigma_rot=PRIOR_ROT):
        self.cams, self.arm = cams, arm
        self.rel = relative(eef, c, R)
        self.prior = (self.rel[0], self.rel[1], sigma_pos, sigma_rot)
        self.looks = []                         # list of views, one entry (2 cameras) per look
        self.last = None

    def look(self, images, eef, jaw):
        """Add one stereo observation and re-solve. Returns the statistics of the newest look alone."""
        masks = V.needle_masks(images, self.cams, eef, jaw)
        e = np.asarray(eef[self.arm], float)
        views = V.make_views(masks, self.cams, (e[:3], Rotation.from_quat(e[3:])))
        self.looks = (self.looks + [views])[-MAX_LOOKS:]
        fit = V.fit_views([v for look in self.looks for v in look], self.rel[0], self.rel[1], prior=self.prior)
        self.rel = (fit['c'], fit['R'])
        self.last = V.view_stats(views, fit['c'], fit['R'])
        self.last['presence'] = V.presence(views, fit['c'], fit['R'])[0]
        return self.last

    def pose(self, eef):
        return compose(eef, self.rel)

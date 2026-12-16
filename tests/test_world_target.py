import unittest
import json
import numpy as np
from scipy.spatial.transform import Rotation
from tests.test_bounded_weld import scene
from surgical_sim.assets import ROOT
from surgical_sim.backends.world_target import WorldTarget


class WorldTargetTests(unittest.TestCase):

    def test_dynamic_parent_rejected(self):
        r,p,c=scene(parent_mass=1)
        with self.assertRaises(ValueError):WorldTarget(r,p,c,[0,0,0])
        self.assertFalse(r.force_controllers)

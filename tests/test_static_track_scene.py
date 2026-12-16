import ast
import unittest
from types import SimpleNamespace
import numpy as np
from surgical_sim.assets import ROOT
from surgical_sim.tasks.static_track_scene import sample_cubes


class StaticSceneTests(unittest.TestCase):

    def test_source_success_nan_and_self_subtraction(self):
        from surgical_sim.envs.ecm_static_track import StaticTrack
        env=StaticTrack.__new__(StaticTrack)
        with np.errstate(invalid='ignore'):
            np.testing.assert_array_equal(env._is_success([[0,0,100],[.01,0,0],[0,0,np.nan]],np.zeros((3,3))),[1,0,0])


import ast
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import ROOT
from surgical_sim.envs.needle_regrasp_bimanual import NeedleRegrasp
from surgical_sim.robots.psm_pair import PsmPair


class NeedleRegraspTests(unittest.TestCase):

    def test_achieved_goal_is_first_waypoint_not_com(self):
        env=NeedleRegrasp.__new__(NeedleRegrasp)
        poses=np.array([[1,2,3,0,0,0,1],[4,5,6,0,0,0,1],[7,8,9,0,0,0,1]],float)
        env.needle_bodies={'baseLink':0,'waypoint_4':1,'waypoint_5':2}
        env.goal=np.array([10,11,12.]);env.pair=SimpleNamespace(observation=lambda:np.zeros(14))
        env.robot=SimpleNamespace(state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda:poses)),
            model=SimpleNamespace(body_com=SimpleNamespace(numpy=lambda:np.zeros((3,3)))))
        obs=env._get_obs()
        np.testing.assert_array_equal(obs['achieved_goal'],[4,5,6])
        np.testing.assert_array_equal(obs['observation'][14:17],[1,2,3])
        np.testing.assert_array_equal(obs['observation'][23:26],[4,5,6])
        np.testing.assert_array_equal(obs['observation'][29:32],[7,8,9])

    def test_reset_attempt_limit_validation(self):
        for limit in (0,-1,1.5):
            with self.assertRaises(ValueError):NeedleRegrasp(max_init_attempts=limit)



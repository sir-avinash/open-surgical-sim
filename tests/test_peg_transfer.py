import ast
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import ROOT
from surgical_sim.envs.peg_transfer import PegTransfer
from surgical_sim.envs.needle_pick import wrap


class PegTests(unittest.TestCase):
    def test_achieved_goal_uses_object_center_not_waypoint(self):
        env=PegTransfer.__new__(PegTransfer)
        state=np.arange(19,dtype=float)
        with patch('surgical_sim.envs.psm.PsmEnv._get_obs',return_value={
                'observation':state,'achieved_goal':state[13:16].copy(),'desired_goal':np.zeros(3)}):
            obs=env._get_obs()
        np.testing.assert_array_equal(obs['achieved_goal'],state[7:10])
        self.assertFalse(np.shares_memory(obs['achieved_goal'],state))


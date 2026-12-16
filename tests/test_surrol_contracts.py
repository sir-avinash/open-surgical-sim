import ast
from types import SimpleNamespace
import unittest
import numpy as np
from surgical_sim.assets import ROOT
from surgical_sim.tasks.contracts import success,needle_reach_oracle,goal_distance,psm_action_target


class ContractTests(unittest.TestCase):


    def test_action_scaling_clipping_and_input_ownership(self):
        a=np.array([2.,-2.,1.,1.,-1.]);saved=a.copy()
        pos,rot,jaw=psm_action_target([.5,0,.7],[0,0,0],a,[[.5,.6],[-.05,.05],[.675,.745]],[0,0,0])
        np.testing.assert_allclose(pos,[.55,-.05,.75]);self.assertAlmostEqual(rot[2],np.pi/6)
        self.assertEqual(jaw,0.);np.testing.assert_array_equal(a,saved)


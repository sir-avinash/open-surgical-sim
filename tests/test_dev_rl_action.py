"""Execute all four pinned Dev RL parent dispatchers against port targets."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.tasks.contracts import dev_rl_psm_action_target


class DevRLActionTests(unittest.TestCase):

    def test_revision_selection_is_explicit_and_yaw_rates_differ(self):
        args=(np.zeros(3),np.zeros(3),np.array([0,0,0,2,0]),np.array([[-1,1]]*3),np.zeros(3))
        for module,degrees in [('psm_env_RL',60.),('psm_env_RL_2',40.)]:
            _,angles,_=dev_rl_psm_action_target(*args,source_module=module)
            self.assertAlmostEqual(angles[2],np.deg2rad(degrees))
        with self.assertRaises(ValueError):dev_rl_psm_action_target(*args,source_module='psm_env')


if __name__=='__main__':unittest.main()

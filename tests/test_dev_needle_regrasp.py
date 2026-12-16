"""Dev physical handoff and reset contracts; no image/trajectory parity claims."""
import json
import ast
import hashlib
from pathlib import Path
import unittest
import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from surgical_sim.envs.dev_needle_regrasp import DevNeedleRegrasp


class DevNeedleRegraspTests(unittest.TestCase):


    def test_reset_settles_and_restarts_command_records(self):
        env=DevNeedleRegrasp(seed=1)
        try:
            env._set_action(np.r_[np.zeros(4),-.8,np.zeros(4),.8])
            self.assertEqual(len(env.psm_1_matrices),1)
            obs=env.reset(seed=1)
            self.assertEqual(env.RESET_SETTLE_STEPS,60)
            self.assertEqual(env.psm_1_matrices,[]);self.assertEqual(env.psm_2_matrices,[])
            self.assertEqual(env._activated,0);self.assertIsNotNone(env._contact_constraint)
            self.assertTrue(np.isfinite(obs['observation']).all())
        finally:env.close()


if __name__=='__main__':unittest.main()

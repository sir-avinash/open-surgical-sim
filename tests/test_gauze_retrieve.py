import ast
import unittest
from types import SimpleNamespace
import numpy as np
from surgical_sim.assets import ROOT
from surgical_sim.envs.gauze_retrieve import GauzeRetrieve


class GauzeTests(unittest.TestCase):
    def test_coupled_rest_height_and_observation(self):
        env=GauzeRetrieve(seed=0)
        try:
            obs=env._get_obs()
            self.assertEqual(obs['observation'].shape,(19,))
            self.assertTrue(env.observation_space.contains(obs))
            # Bullet 3.2.7: source table/tray/gauze at scale 5, gravity -9.81,
            # spawn z=3.436, 60 ticks at 1/240 s. Native compliant contacts
            # previously sank through the tray by 14 mm in this scene.
            self.assertAlmostEqual(obs['achieved_goal'][2],3.3996803683513024,delta=1e-4)
            np.testing.assert_array_equal(obs['observation'][7:10],obs['achieved_goal'])
        finally:env.close()


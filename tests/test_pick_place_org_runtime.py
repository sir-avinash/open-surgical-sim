import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.pick_place_org import PickAndPlace,PickAndPlaceHaptic


class FullRuntimeTests(unittest.TestCase):

    def test_real_binding_uses_contacted_frame_and_child(self):
        env=PickAndPlace(seed=0,max_episode_steps=1)
        try:
            weld=env._attach(0,9,9,2.)
            self.assertEqual(weld.child,env.source_bodies[9]['baseLink']);self.assertEqual(weld.max_force,2.)
            mapping=env.robot.solver.mjc_body_to_newton.numpy()[0]
            selected=int(np.flatnonzero(mapping==env.source_bodies[9]['baseLink'])[0])
            rotation=Rotation.from_matrix(weld.data.xmat[weld.native_parent].reshape(3,3))
            anchor=weld.data.xipos[weld.native_parent]+rotation.apply(weld.offset)
            np.testing.assert_allclose(anchor,weld.data.xipos[selected],atol=1e-12,rtol=0)
            np.testing.assert_allclose(anchor,weld.data.xipos[weld.native_child],atol=1e-12,rtol=0)
            weld.release();self.assertNotIn(weld,env.robot.force_controllers)
        finally:env.close()


if __name__=='__main__':unittest.main()

import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import unittest
import mujoco
import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from surgical_sim.envs.peg_board_scene import PegBoardScene
from surgical_sim.backends.compiler_geometry import solver_with_zero_box_proxies


class PegBoardSceneTests(unittest.TestCase):

    def test_proxy_restore_on_compiler_failure_and_native_guard(self):
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()
        builder=newton.ModelBuilder();body=builder.add_body(mass=0.)
        builder.add_shape_box(body=body,hx=0.,hy=0.,hz=0.)
        model=builder.finalize(device='cpu');before=model.shape_scale.numpy().copy()
        with self.assertRaisesRegex(ValueError,'Newton contact'):
            solver_with_zero_box_proxies(model,use_mujoco_contacts=True)
        with self.assertRaisesRegex(ValueError,'Warp integration'):
            solver_with_zero_box_proxies(model,use_mujoco_contacts=False,use_mujoco_cpu=True)
        with patch('newton.solvers.SolverMuJoCo',side_effect=RuntimeError('compiler failed')):
            with self.assertRaisesRegex(RuntimeError,'compiler failed'):
                solver_with_zero_box_proxies(model,use_mujoco_contacts=False)
        np.testing.assert_array_equal(model.shape_scale.numpy(),before)


if __name__=='__main__':unittest.main()

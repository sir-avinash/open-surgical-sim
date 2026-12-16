import json
from pathlib import Path
import unittest
import numpy as np
import warp as wp
from surgical_sim.backends.motor_contact import solve_motor_contact_rows
from surgical_sim.backends.warp_constraints import solve_motor_contact_batch




class WarpConstraintTests(unittest.TestCase):
    device='cpu'
    @classmethod
    def setUpClass(cls):
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()


    def test_heterogeneous_batches_against_numpy(self):
        rng=np.random.default_rng(13);problems=[]
        for size in [1,3,5,8,12,20]:
            A=rng.normal(size=(size,size));W=A@A.T+np.eye(size)*.3
            bounded=min(2,size);friction_count=max(0,(size-bounded)//2);normal_end=size-friction_count
            normals=rng.integers(bounded,normal_end,size=friction_count) if friction_count else []
            problems.append(dict(inverse_effective_mass=W,velocity_error=rng.normal(size=size),motor_limits=[2.]*bounded,
                                 friction_normals=normals,friction_coefficients=rng.uniform(.1,1.,size=friction_count)))
        results=solve_motor_contact_batch(problems,1/240,device=self.device)
        for problem,result in zip(problems,results):
            expected=solve_motor_contact_rows(**problem,dt=1/240)
            np.testing.assert_allclose(result.impulse,expected.impulse,atol=1e-12)
            np.testing.assert_allclose(result.row_velocity_error,expected.row_velocity_error,atol=1e-11)
            self.assertEqual(result.iterations,expected.iterations)
        # Separate batches must never retain impulses from earlier calls.
        again=solve_motor_contact_batch(list(reversed(problems)),1/240,device=self.device)
        for a,b in zip(results,reversed(again)):np.testing.assert_array_equal(a.impulse,b.impulse)

    def test_invalid_batch_rejected_before_launch(self):
        with self.assertRaises(ValueError):solve_motor_contact_batch([],1/240)
        bad=dict(inverse_effective_mass=[[1]],velocity_error=[0],motor_limits=[-1])
        with self.assertRaises(ValueError):solve_motor_contact_batch([bad],1/240)

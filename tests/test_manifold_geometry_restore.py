"""Temporary collision dispatch must preserve the model's authored geometry."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import newton
import numpy as np
import warp as wp
from surgical_sim.backends.warp_manifold_motor import WarpManifoldMotor
from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor


class GeometryRestoreTests(unittest.TestCase):
    def test_cpu_buffers_restored_after_sharp_query(self):
        model=SimpleNamespace(shape_type=wp.array([int(newton.GeoType.BOX)],dtype=wp.int32,device='cpu'),
            shape_margin=wp.array([.001],dtype=wp.float32,device='cpu'),
            shape_scale=wp.array([[.0035,.0255,.0045]],dtype=wp.vec3,device='cpu'))
        motor=object.__new__(WarpManifoldMotor);motor.robot=SimpleNamespace(model=model)
        motor._records=lambda:[]
        margin=model.shape_margin.numpy().copy();scale=model.shape_scale.numpy().copy()
        with patch.object(WarpCoupledContactMotor,'_forward_with_contacts'):
            motor._generated_records()
        np.testing.assert_array_equal(model.shape_margin.numpy(),margin)
        np.testing.assert_array_equal(model.shape_scale.numpy(),scale)


if __name__=='__main__':unittest.main()

import json
from pathlib import Path
import unittest
import numpy as np
from scipy.optimize import minimize
from surgical_sim.backends.bounded_constraint import solve_bounded_rows

class BoundedConstraintTests(unittest.TestCase):

    def test_coupled_rows_against_independent_convex_optimizer(self):
        rng=np.random.default_rng(18)
        for _ in range(20):
            A=rng.normal(size=(6,6));W=A@A.T+np.eye(6)
            v=rng.normal(size=6);dt=1/240;caps=rng.uniform(1,100,6)
            actual=solve_bounded_rows(W,v,dt,caps)
            ref=minimize(lambda x:.5*x@W@x+v@x,np.zeros(6),jac=lambda x:W@x+v,
                         bounds=list(zip(-caps*dt,caps*dt)),method='SLSQP',
                         options={'ftol':1e-14,'maxiter':5000})
            self.assertTrue(ref.success,ref.message)
            np.testing.assert_allclose(actual.impulse,ref.x,atol=2e-7,rtol=0)
            self.assertTrue(np.all(np.abs(actual.force)<=caps+1e-12))

    def test_unloaded_rows_and_invalid_inputs(self):
        W=np.array([[2.,.4],[.4,1.]])
        v=np.array([.01,-.01])
        np.testing.assert_allclose(solve_bounded_rows(W,v,1/240).impulse,-np.linalg.solve(W,v),atol=1e-9)
        for matrix,velocity,dt in [(np.zeros((2,2)),v,.01),(W,[np.nan,0],.01),(W,v,0)]:
            with self.assertRaises(ValueError):solve_bounded_rows(matrix,velocity,dt)
        with self.assertRaises(RuntimeError):solve_bounded_rows(W,v,1/240,max_iterations=1,tolerance=1e-15)

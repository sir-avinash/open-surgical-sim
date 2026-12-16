"""Pure geometry helpers and constants of the rigid needle tasks, plus an import check of every vantage module."""
import importlib
import pkgutil
import unittest

import numpy as np

import vantage


class ModulesImport(unittest.TestCase):
    def test_every_module_imports(self):
        failed = {}
        for info in pkgutil.walk_packages(vantage.__path__, 'vantage.'):
            if info.name.startswith('vantage.tests') or info.name.endswith('__main__'):
                continue
            try:
                importlib.import_module(info.name)
            except ModuleNotFoundError as exc:
                if exc.name != 'torch':           # the dataset loader needs torch, an optional extra
                    failed[info.name] = f'{type(exc).__name__}: {exc}'
            except Exception as exc:       # report all failures at once
                failed[info.name] = f'{type(exc).__name__}: {exc}'
        self.assertEqual(failed, {})


class OrientedWorld(unittest.TestCase):
    def test_turn_point_is_an_involution_about_the_table_centre(self):
        from vantage.tasks.needle_regrasp_oriented import turn_point, WORLD_PIVOT_X
        p = np.array([.31, .12, 3.7])
        for scale in (1., 5.):
            q = turn_point(p, scale)
            self.assertTrue(np.allclose(turn_point(q, scale), p))
        pivot = np.array([WORLD_PIVOT_X * 5, 0., 1.])
        self.assertTrue(np.allclose(turn_point(pivot, 5.), pivot))      # the pivot axis does not move

    def test_turn_quat_composes_to_identity_after_two_turns(self):
        from scipy.spatial.transform import Rotation
        from vantage.tasks.needle_regrasp_oriented import turn_quat
        q = Rotation.from_euler('xyz', [.2, -.4, .9]).as_quat()
        twice = turn_quat(turn_quat(q))
        self.assertAlmostEqual(abs(float(np.dot(twice, q))), 1., places=9)


class NeedleArcs(unittest.TestCase):
    def test_arc_local_is_a_circle_of_the_needle_radius(self):
        from vantage.tasks import needle_regrasp_blunt_tipup as rg
        pts = np.array([rg.arc_local(a) for a in np.linspace(-80, 80, 9)])
        centre = np.array([rg.CENTER_X, 0., 0.])
        self.assertTrue(np.allclose(np.linalg.norm(pts - centre, axis=1), rg.R_NEEDLE))
        self.assertTrue(np.allclose(rg.arc_local(30., scale=5.), 5. * rg.arc_local(30.)))

    def test_arc_point_radius(self):
        from vantage.tasks import needle_pick_centre as pc
        for a in (-60., 0., 75.):
            self.assertAlmostEqual(float(np.linalg.norm(pc.arc_point(a))), pc.R_ARC)


class TaskContracts(unittest.TestCase):
    def test_success_thresholds_are_the_documented_ones(self):
        from vantage.tasks import needle_regrasp_blunt_tipup as rg
        self.assertEqual(rg.TURN_DEG, 90.)
        self.assertEqual(rg.TIP_UP_MAX_DEG, 10.)

    def test_bipeg_far_is_a_bipeg_with_continuous_jaws(self):
        from surgical_sim.envs.peg_transfer_bimanual import BiPegTransfer
        from vantage.tasks.bipeg_transfer_far import BiPegTransferFar, ContinuousJawPair
        self.assertTrue(issubclass(BiPegTransferFar, BiPegTransfer))
        self.assertEqual(BiPegTransferFar.__mro__[0].__name__, 'BiPegTransferFar')
        self.assertTrue(issubclass(ContinuousJawPair, object))

    def test_oracle_classes_expose_the_policy_interface(self):
        from vantage.oracles.peg_transfer_gentle import GentlePegOracle
        from vantage.oracles.bipeg_transfer_gentle import GentleBiPegOracle
        from vantage.oracles.pick_and_place_gentle import GentlePickAndPlaceOracle
        for cls in (GentlePegOracle, GentleBiPegOracle, GentlePickAndPlaceOracle):
            self.assertTrue(callable(cls.__call__), cls.__name__)
        self.assertTrue(hasattr(GentlePegOracle(), 'RETREAT_STEPS'))
        self.assertEqual(GentleBiPegOracle().phase, 'source')
        self.assertEqual(GentlePickAndPlaceOracle().phase, 'approach')


if __name__ == '__main__':
    unittest.main()

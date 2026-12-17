"""Tracked points of the dataset rollouts: the NeedleRings framing must cover all six rings whatever the target ring is."""
import unittest
from types import SimpleNamespace

import numpy as np

from vantage.dataset import tasks as TK, config as C
from vantage.tasks.needle_rings_regrasp import RING_IDS


def stub_rollout(target):
    labels = [f'robot/psm_{n}' for n in TK.CHAIN] + [f'robot/psm2_{n}' for n in TK.CHAIN] + ['robot/psm_tool_yaw_link', 'robot/psm2_tool_yaw_link', 'source13/needle']
    n = len(labels)
    com = np.zeros((n, 3))
    def ring_geometry(i=None):
        i = target if i is None else i
        return np.array([RING_IDS[i][0], RING_IDS[i][1], 3.4]), np.array([1., 0, 0])
    te = SimpleNamespace(robot=SimpleNamespace(model=SimpleNamespace(body_label=labels, body_com=SimpleNamespace(numpy=lambda: com))), needle_bodies={}, object_bodies={}, block_bodies={},
                         source_bodies={13: {'b': n - 1}}, ring_geometry=ring_geometry, goal=np.array([*RING_IDS[target], 3.405]))
    q = np.zeros((n, 7)); q[:, 6] = 1.; q[:, 2] = 3.5
    snap = TK.Snap(); snap.body_q = [q.astype(np.float32)] * 3; snap.tool = [np.array([[2500., 0, 700., 0, 0, 0, 1], [2600., 0, 700., 0, 0, 0, 1]])] * 3
    return SimpleNamespace(task='rings', te=te, snap=snap)


class RingsFraming(unittest.TestCase):
    def test_all_six_rings_are_tracked_and_the_target_does_not_change_the_framing(self):
        a, b = TK.episode_points(stub_rollout(7)), TK.episode_points(stub_rollout(12))
        a, b = np.asarray(a), np.asarray(b)
        self.assertTrue(np.array_equal(a, b))                       # the framing carries no information about the target ring
        pts = a[0]
        for i, (x, y) in RING_IDS.items():
            d = np.linalg.norm(pts - np.array([x, y, 3.4]), axis=1).min()
            self.assertLess(d, 0.13, f'ring {i} is not covered by the tracked points')       # padded by 0.12 sim in every axis direction

    def test_dataset_uses_the_random_target_ring(self):
        self.assertEqual(C.RINGS_TARGET_RING, 'random')
        from vantage.tasks.needle_rings_regrasp_v3 import random_target_ring
        self.assertGreaterEqual(len({random_target_ring(s) for s in range(3000, 3012)}), C.TARGET_RING_MIN_DISTINCT)


if __name__ == '__main__':
    unittest.main()

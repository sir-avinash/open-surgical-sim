"""Stretch-break kernel: agreement with the NumPy reference on random and structured inputs, on CPU and CUDA."""
import unittest

import numpy as np
import warp as wp

from surgical_sim.softbody.stretch_break import BROKEN, NAN_ELEMENTS, measure_and_break, measure_and_break_numpy

wp.config.quiet = True
DEVICES = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])


def run(device, positions, edges, element_edges, rest, active, threshold):
    p = wp.array(np.asarray(positions, np.float32), dtype=wp.vec3, device=device)
    e = wp.array(np.asarray(edges, np.int32), dtype=wp.vec2i, device=device)
    ee = wp.array(np.asarray(element_edges, np.int32), dtype=wp.int32, device=device)
    r = wp.array(np.asarray(rest, np.float32), dtype=wp.float32, device=device)
    a = wp.array(np.asarray(active, np.int32), dtype=wp.int32, device=device)
    stretch, counters = measure_and_break(p, e, ee, r, a, threshold)
    c = counters.numpy()
    return stretch.numpy(), a.numpy(), int(c[BROKEN]), int(c[NAN_ELEMENTS])


def random_mesh(rng, nodes=60, elements=200, k=6):
    positions = rng.normal(size=(nodes, 3)).astype(np.float32)
    edges = np.stack([rng.integers(0, nodes, size=elements * k), rng.integers(0, nodes, size=elements * k)], 1).astype(np.int32)
    element_edges = np.arange(elements * k, dtype=np.int32).reshape(elements, k)
    element_edges[rng.random(element_edges.shape) < 0.15] = -1
    rest = rng.uniform(0.05, 1.5, size=len(edges)).astype(np.float32)
    rest[rng.random(len(rest)) < 0.05] = 0.0
    active = (rng.random(elements) < 0.8).astype(np.int32)
    return positions, edges, element_edges, rest, active


class StretchBreakTests(unittest.TestCase):

    def check(self, device, args, threshold):
        got = run(device, *args, threshold)
        want = measure_and_break_numpy(*args, threshold)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(got[1], want[1])
        self.assertEqual(got[2:], want[2:])
        return got

    def test_random_inputs_match_reference(self):
        for device in DEVICES:
            for seed in range(5):
                args = random_mesh(np.random.default_rng(seed))
                threshold = 1.01 * float(np.median(measure_and_break_numpy(*args, 1.0)[0][args[4] != 0]))
                got = self.check(device, args, threshold)
                self.assertGreater(got[2], 0)
                self.assertLess(got[2], int(args[4].sum()))

    def test_threshold_boundary_is_strict(self):
        # A 3-4-5 edge has length exactly 5; rest 2.5 gives ratio exactly 2.
        positions = [[0, 0, 0], [3, 4, 0]]
        edges, element_edges, rest = [[0, 1]], [[0]], [2.5]
        for device in DEVICES:
            at = run(device, positions, edges, element_edges, rest, [1], 2.0)
            self.assertEqual((at[1].tolist(), at[2]), ([1], 0))
            self.assertEqual(float(at[0][0]), 2.0)
            below = run(device, positions, edges, element_edges, rest, [1], np.nextafter(np.float32(2.0), np.float32(0)))
            self.assertEqual((below[1].tolist(), below[2]), ([0], 1))
            above = run(device, positions, edges, element_edges, rest, [1], np.nextafter(np.float32(2.0), np.float32(3)))
            self.assertEqual((above[1].tolist(), above[2]), ([1], 0))

    def test_element_breaks_on_its_worst_edge_and_padding_is_ignored(self):
        positions = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
        edges, rest = [[0, 1], [1, 2], [0, 2]], [1., 1., 1.]
        element_edges = [[0, 1, -1], [0, -1, -1], [2, 0, 1]]
        for device in DEVICES:
            stretch, active, broken, nan = run(device, positions, edges, element_edges, rest, [1, 1, 1], 2.5)
            np.testing.assert_allclose(stretch, [2., 1., 3.])
            self.assertEqual((active.tolist(), broken, nan), ([1, 1, 0], 1, 0))

    def test_zero_rest_length_is_guarded(self):
        positions = [[0, 0, 0], [5, 0, 0]]
        for device in DEVICES:
            stretch, active, broken, nan = run(device, positions, [[0, 1]], [[0]], [0.0], [1], 1.0)
            self.assertEqual((stretch.tolist(), active.tolist(), broken, nan), ([0.0], [1], 0, 0))

    def test_nan_positions_are_reported_and_do_not_break(self):
        positions = [[0, 0, 0], [1, 0, 0], [np.nan, 0, 0], [9, 0, 0]]
        edges, rest = [[0, 1], [1, 2], [0, 3]], [1., 1., 1.]
        element_edges = [[0, 1], [1, -1], [0, 2]]  # nan edge only / nan edge with a finite one / a stretched edge only
        for device in DEVICES:
            stretch, active, broken, nan = run(device, positions, edges, element_edges, rest, [1, 1, 1], 2.0)
            self.assertEqual(nan, 2)
            self.assertEqual(active.tolist(), [1, 1, 0])
            np.testing.assert_allclose(stretch, [1., 0., 9.])
            self.assertEqual(broken, 1)

    def test_inactive_elements_stay_inactive_and_report_zero(self):
        positions = [[0, 0, 0], [1, 0, 0]]
        for device in DEVICES:
            stretch, active, broken, nan = run(device, positions, [[0, 1]], [[0], [0]], [0.1], [0, 1], 2.0)
            self.assertEqual((stretch.tolist(), active.tolist(), broken), ([0.0, 10.0], [0, 0], 1))

    def test_empty_inputs(self):
        for device in DEVICES:
            stretch, active, broken, nan = run(device, np.zeros((2, 3)), np.zeros((0, 2)), np.zeros((0, 4)), np.zeros(0), np.zeros(0), 2.0)
            self.assertEqual((len(stretch), broken, nan), (0, 0, 0))

    def test_infinite_stretch_breaks(self):
        positions = [[0, 0, 0], [np.inf, 0, 0]]
        for device in DEVICES:
            stretch, active, broken, nan = run(device, positions, [[0, 1]], [[0]], [1.0], [1], 2.0)
            self.assertEqual((active.tolist(), broken, nan), ([0], 1, 0))


if __name__ == '__main__':
    unittest.main()

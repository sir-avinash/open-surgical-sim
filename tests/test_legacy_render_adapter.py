import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from surgical_sim.learning.samplers import Sampler
from surgical_sim.rendering.legacy import LegacyRenderAdapter
from tests.test_learning_sampler import Environment


class LegacyRenderTests(unittest.TestCase):
    def test_sampler_retains_pre_action_frames_from_reused_camera_buffer(self):
        env = Environment()
        buffer = np.zeros((2, 2, 3), dtype=np.uint8)
        closed = []
        def capture():
            buffer.fill(env.time)
            return {'rgb': buffer}
        view = SimpleNamespace(capture=capture, close=lambda: closed.append('view'))
        env.close = lambda: closed.append('env')
        agent = SimpleNamespace(get_action=lambda obs, noise: np.zeros(1))
        with patch('surgical_sim.rendering.factory.create_view', return_value=view) as factory:
            with LegacyRenderAdapter(env) as adapter:
                self.assertIs(adapter.action_space, env.action_space)
                status, batch, steps = Sampler(adapter, agent, 3).sample_episode(False, render=True)
                self.assertEqual(steps, 3)
                np.testing.assert_array_equal([f[0, 0, 0] for f in status.image], [0, 1, 2])
                np.testing.assert_array_equal(batch.obs[0, :, 0], [0, 1, 2, 3])
                factory.assert_called_once_with(env, None)
            adapter.close()
        self.assertEqual(closed, ['view'])
        with self.assertRaises(RuntimeError):adapter.render()

    def test_capture_failure_closes_view_without_closing_borrowed_environment(self):
        closed = []
        env = SimpleNamespace(close=lambda: closed.append('env'))
        def capture():raise RuntimeError('camera failed')
        view = SimpleNamespace(capture=capture, close=lambda: closed.append('view'))
        with patch('surgical_sim.rendering.factory.create_view', return_value=view):
            with self.assertRaisesRegex(RuntimeError, 'camera failed'):
                with LegacyRenderAdapter(env) as adapter:adapter.render()
        self.assertEqual(closed, ['view'])

    def test_invalid_mode_does_not_allocate_view(self):
        with patch('surgical_sim.rendering.factory.create_view') as factory:
            with LegacyRenderAdapter(Environment()) as adapter:
                with self.assertRaises(ValueError):adapter.render('human')
            factory.assert_not_called()


if __name__ == '__main__':unittest.main()

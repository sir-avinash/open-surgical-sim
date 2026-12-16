import unittest
from unittest.mock import Mock, patch

from surgical_sim.learning.environment import training_environment


class TrainingEnvironmentTests(unittest.TestCase):
    def test_nonrendered_task_never_starts_isaac(self):
        env = Mock()
        with patch('surgical_sim.envs.make', return_value=env) as make, \
             patch('surgical_sim.learning.environment._start_isaac') as start:
            with training_environment('NeedleReach-v0', seed=3) as actual:
                self.assertIs(actual, env)
            make.assert_called_once_with('NeedleReach-v0', allow_experimental=False, seed=3)
            start.assert_not_called()
        env.close.assert_called_once_with()

    def test_rendered_cleanup_order_and_training_failure(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                calls = []
                env, app = Mock(), Mock()
                env.close.side_effect = lambda: calls.append('env')
                app.close.side_effect = lambda **kwargs: calls.append(('app', kwargs))
                with patch('surgical_sim.envs.make', return_value=env), \
                     patch('surgical_sim.learning.environment._start_isaac', return_value=app):
                    try:
                        with training_environment('StaticTrack-v0', experimental=True) as actual:
                            self.assertIs(actual, env)
                            if failed:
                                raise RuntimeError('training failed')
                    except RuntimeError:
                        self.assertTrue(failed)
                self.assertEqual(calls, ['env', ('app', {'exit_code': int(failed)})])

    def test_creation_and_close_failures_still_close_application(self):
        for creation in (False, True):
            with self.subTest(creation=creation):
                env, app = Mock(), Mock()
                if not creation:
                    env.close.side_effect = RuntimeError('close failed')
                with patch('surgical_sim.envs.make', return_value=env,
                           side_effect=RuntimeError('creation failed') if creation else None), \
                     patch('surgical_sim.learning.environment._start_isaac', return_value=app):
                    with self.assertRaises(RuntimeError):
                        with training_environment('StaticTrack-v0', experimental=True):
                            pass
                app.close.assert_called_once_with(exit_code=1)

    def test_invalid_contract_and_experimental_gate_precede_startup(self):
        with patch('surgical_sim.envs.make') as make, \
             patch('surgical_sim.learning.environment._start_isaac') as start:
            for task, experimental in [('unknown', False), ('StaticTrack-v0', False),
                                       ('ActiveTrack-v0', True)]:
                with self.assertRaises(ValueError):
                    with training_environment(task, experimental=experimental):
                        pass
            make.assert_not_called()
            start.assert_not_called()


class RenderEnvironmentTests(unittest.TestCase):
    def test_optional_video_starts_and_closes_isaac_for_state_task(self):
        env=Mock();app=Mock()
        with patch('surgical_sim.envs.make',return_value=env),patch('surgical_sim.learning.environment._start_isaac',return_value=app) as start:
            with training_environment('NeedleReach-v0',render=True) as actual:
                self.assertIs(actual,env);start.assert_called_once()
        env.close.assert_called_once();app.close.assert_called_once_with(exit_code=0)


if __name__ == '__main__':
    unittest.main()

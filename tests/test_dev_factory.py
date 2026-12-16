"""Revision-safe factory and real CPU Gym transitions for Dev candidates."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from surgical_sim.envs import DEV_RUNTIMES,RUNTIMES,make,register_gymnasium,runtime_spec
from surgical_sim.tasks.catalog import catalog


class DevFactoryTests(unittest.TestCase):

    def test_gate_precedes_import_and_source_is_not_forwarded(self):
        with patch('surgical_sim.envs.import_module') as loader:
            for task in DEV_RUNTIMES:
                with self.assertRaisesRegex(NotImplementedError,'allow_experimental'):make(task,source='dev')
            loader.assert_not_called()
            for task,spec in DEV_RUNTIMES.items():
                module,name=spec.entry_point.split(':');constructor=Mock(return_value=SimpleNamespace())
                loader.return_value=SimpleNamespace(**{name:constructor})
                env=make(task,source='dev',allow_experimental=True,seed=17)
                constructor.assert_called_once_with(seed=17)
                loader.assert_called_with('.'+module,'surgical_sim.envs')
                self.assertIs(env.runtime_spec,spec)

    def test_real_candidate_gym_reset_step_and_horizon(self):
        import gymnasium as gym
        register_gymnasium();register_gymnasium()
        for task,spec in DEV_RUNTIMES.items():
            if not spec.candidate:continue
            with self.subTest(task=task):
                registered=gym.spec('surgical_sim_dev/'+task)
                self.assertEqual(registered.kwargs,dict(task_id=task,source='dev'))
                kwargs={'trajectory_seed':17} if task=='ActiveTrack-v0' else {}
                env=gym.make('surgical_sim_dev/'+task,allow_experimental=True,seed=0,**kwargs)
                try:
                    obs,info=env.reset(seed=0)
                    self.assertEqual(info,{})
                    self.assertTrue(env.observation_space.contains(obs))
                    spaces=env.observation_space
                    if isinstance(obs,dict):
                        for key,value in obs.items():self.assertEqual(value.dtype,spaces[key].dtype)
                    else:self.assertEqual(obs.dtype,spaces.dtype)
                    legacy=env.unwrapped.legacy
                    self.assertIs(legacy.runtime_spec,spec)
                    action=np.zeros(env.action_space.shape,dtype=env.action_space.dtype)
                    obs,reward,terminated,truncated,info=env.step(action)
                    self.assertTrue(env.observation_space.contains(obs));self.assertTrue(np.isfinite(reward))
                    self.assertFalse(truncated)
                    # Exercise the wrapper boundary without claiming an oracle episode.
                    env._elapsed_steps=spec.max_episode_steps-1
                    _,_,_,truncated,_=env.step(action)
                    self.assertTrue(truncated)
                finally:env.close()


if __name__=='__main__':unittest.main()

import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from surgical_sim.envs import RUNTIMES,make,register_gymnasium
from surgical_sim.tasks.catalog import catalog


class TaskFactoryTests(unittest.TestCase):
    def test_bimanual_column_action_and_clipping(self):
        import numpy as np
        from surgical_sim.envs.peg_transfer_bimanual import BiPegTransfer
        env=BiPegTransfer.__new__(BiPegTransfer);actions=[]
        env.pair=SimpleNamespace(apply_action=lambda a:actions.append(a.copy()) or {})
        env.robot=SimpleNamespace(step=lambda:None);env._activated=-1;env.elapsed_steps=0
        env._release_arm=lambda arm:None;env.jaw_contacts=lambda arm:[False,False]
        env.goal=np.zeros(3);env._get_obs=lambda:{'achieved_goal':np.zeros(3)}
        values=np.linspace(-2,2,10).reshape(10,1);saved=values.copy()
        env.step(values)
        np.testing.assert_array_equal(actions[0],np.clip(values[:,0],-1,1))
        np.testing.assert_array_equal(values,saved)
        for invalid in (np.zeros((1,10)),np.full(10,np.nan),np.zeros(9)):
            with self.assertRaises(ValueError):env.step(invalid)
        self.assertEqual(len(actions),1)


    def test_explicit_experimental_gate_and_dispatch(self):
        with patch('surgical_sim.envs.import_module') as loader:
            with self.assertRaises(NotImplementedError):make('not-a-task')
            for task,spec in RUNTIMES.items():
                if spec.experimental:
                    with self.assertRaisesRegex(NotImplementedError,'allow_experimental=True'):make(task)
            loader.assert_not_called()
            for task,spec in RUNTIMES.items():
                module,name=spec.entry_point.split(':');constructor=Mock(return_value=SimpleNamespace())
                loader.return_value=SimpleNamespace(**{name:constructor})
                result=make(task,allow_experimental=True,seed=17)
                loader.assert_called_with('.'+module,'surgical_sim.envs')
                self.assertIs(result.runtime_spec,spec)
                self.assertEqual(constructor.call_args.kwargs['seed'],17)
                if task=='NeedlePick-v0':
                    from surgical_sim.backends.coupled_motor import CoupledContactMotor
                    self.assertIs(constructor.call_args.kwargs['controller_factory'],CoupledContactMotor)

    def test_gym_registration_is_idempotent_and_namespaced(self):
        import gymnasium as gym
        register_gymnasium();register_gymnasium()
        for task,spec in RUNTIMES.items():
            registered=gym.spec('surgical_sim/'+task)
            self.assertEqual(registered.kwargs,{'task_id':task})
            self.assertEqual(registered.max_episode_steps,spec.max_episode_steps)
            self.assertEqual(registered.nondeterministic,task=='ActiveTrack-v0')

    def test_tracking_loss_and_horizon_are_independent(self):
        from surgical_sim.envs.gymnasium_adapter import SurrolEnv
        env=SurrolEnv.__new__(SurrolEnv)
        for lost,truncated in [(False,False),(True,False),(False,True),(True,True)]:
            info={'target_lost':lost,'TimeLimit.truncated':truncated}
            env.legacy=SimpleNamespace(step=lambda a:([0],1.,lost or truncated,info))
            _,_,terminated,timeout,_=env.step([0])
            self.assertEqual(terminated,lost);self.assertEqual(timeout,truncated)

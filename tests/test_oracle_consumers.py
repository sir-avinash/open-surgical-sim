import unittest
import contextlib
import io
import json
from unittest.mock import Mock,patch
from types import SimpleNamespace
import numpy as np
from gymnasium import spaces
from surgical_sim.tasks.oracle import oracle_action
from surgical_sim.learning.episodes import collect_episode


class OracleConsumerTests(unittest.TestCase):
    def test_vector_tuple_and_owned_result(self):
        action=np.arange(10,dtype=float)/10
        env=SimpleNamespace(action_space=spaces.Box(-1.,1.,(10,)), get_oracle_action=lambda obs:(action,7))
        result=oracle_action(env,{})
        np.testing.assert_array_equal(result,action)
        result[0]=99
        self.assertEqual(action[0],0)
        env.action_space=spaces.Box(-1.,1.,(2,))
        env.get_oracle_action=lambda obs:(.2,-.3)
        np.testing.assert_array_equal(oracle_action(env,{}),[.2,-.3])
        for invalid in ([1],np.full(2,np.nan),np.zeros((2,1))):
            env.get_oracle_action=lambda obs:invalid
            with self.assertRaises(ValueError):oracle_action(env,{})

    def test_tuple_oracle_collection_in_legacy_and_gym(self):
        import gymnasium as gym
        from surgical_sim.envs.gymnasium_adapter import SurrolEnv
        for use_gym in (False,True):
            with self.subTest(gym=use_gym):
                obs={'observation':np.zeros(35),'achieved_goal':np.zeros(3),'desired_goal':np.ones(3)}
                legacy=SimpleNamespace(max_episode_steps=3,action_space=spaces.Box(-1.,1.,(10,)),
                    observation_space=spaces.Dict({k:spaces.Box(-np.inf,np.inf,v.shape,dtype=np.float64) for k,v in obs.items()}))
                calls=[]
                legacy.reset=lambda seed=None:{k:v.copy() for k,v in obs.items()}
                legacy.get_oracle_action=lambda observation:(np.arange(10)/10,2)
                def step(action):
                    calls.append(action.copy())
                    done=len(calls)==3
                    return {k:v.copy() for k,v in obs.items()},-1.,done,{'TimeLimit.truncated':done}
                legacy.step=step
                if use_gym:
                    adapted=SurrolEnv.__new__(SurrolEnv);adapted.legacy=legacy
                    adapted.action_space=legacy.action_space;adapted.observation_space=legacy.observation_space
                    env=gym.wrappers.TimeLimit(adapted,max_episode_steps=3)
                else:env=legacy
                frames=[]
                batch,status=collect_episode(env,seed=0,on_frame=lambda frame:frames.append((frame,len(calls))))
                self.assertEqual(frames,[(0,0),(1,1),(2,2),(3,3)])
                self.assertEqual(status['steps'],3)
                self.assertEqual(batch.actions.shape,(1,3,10))
                np.testing.assert_array_equal(batch.actions[0],np.tile(np.arange(10)/10,(3,1)))
                np.testing.assert_array_equal(batch.dones[0,:,0],[0,0,1])


    def test_public_rollout_dispatches_only_action_vector(self):
        from surgical_sim.cli import main
        calls=[]
        env=SimpleNamespace(action_space=spaces.Box(-1.,1.,(10,)),max_episode_steps=3,
            _get_obs=lambda:{},get_oracle_action=lambda obs:(np.zeros(10),4),close=Mock())
        def step(action):
            self.assertEqual(action.shape,(10,))
            calls.append(action.copy())
            return {},0.,False,{'is_success':True}
        env.step=step
        output=io.StringIO()
        with patch('sys.argv',['surgical-sim','rollout','BiPegBoardRL-v0','--experimental']),patch('surgical_sim.envs.make',return_value=env),contextlib.redirect_stdout(output):
            main()
        self.assertEqual(len(calls),1)
        self.assertTrue(json.loads(output.getvalue())['success'])
        env.close.assert_called_once()


if __name__=='__main__':unittest.main()

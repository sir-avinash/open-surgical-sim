import unittest
import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from surgical_sim.learning.episodes import validate_episodes,save_episodes
from scripts.replay_evaluation import replay_episode,main


class Env:
    def reset(self,seed=None):
        self.position=0.;self.steps=0
        return self.obs()
    def obs(self):
        return {'observation':np.array([self.position]),'achieved_goal':np.array([self.position]),'desired_goal':np.array([2.])}
    def step(self,action):
        self.steps+=1;self.position+=action[0]
        return self.obs(),float(self.position==2.)-1,self.steps==2,{'is_success':self.position==2.}


class EvaluationReplayTests(unittest.TestCase):
    def data(self):
        return validate_episodes(dict(obs=np.array([[[0.],[1.],[2.]]]),ag=np.array([[[0.],[1.],[2.]]]),
            g=np.array([[[2.],[2.]]]),actions=np.ones((1,2,1)),dones=np.array([[[False],[True]]])))
    def test_exact_replay(self):
        result=replay_episode(Env(),self.data(),0,3)
        self.assertTrue(result['passed']);self.assertEqual(result['first_success_step'],2)
        self.assertEqual(result['max_abs_errors'],{'obs':0.,'ag':0.,'g':0.})
    def test_reset_goal_is_not_invented_from_first_post_action_goal(self):
        class ChangingGoalEnv(Env):
            def obs(self):
                obs=super().obs()
                obs['desired_goal']=np.array([0. if self.steps==0 else 2.])
                return obs
        result=replay_episode(ChangingGoalEnv(),self.data(),0,3)
        self.assertTrue(result['passed'])
        self.assertEqual(result['max_abs_errors']['g'],0.)

    def test_post_action_goal_mismatch_is_detected(self):
        data=self.data();data.g[0,0,0]=9.
        result=replay_episode(Env(),data,0,3)
        self.assertFalse(result['passed']);self.assertEqual(result['max_abs_errors']['g'],7.)

    def test_intermediate_observation_mismatch_is_retained(self):
        data=self.data();data.obs[0,1,0]=5.
        result=replay_episode(Env(),data,0,3)
        self.assertFalse(result['passed']);self.assertEqual(result['max_abs_errors']['obs'],4.)
        self.assertTrue(result['success'])
    def test_report_and_exit_status_survive_process_terminating_cleanup(self):
        for mismatch in (False,True):
            with self.subTest(mismatch=mismatch),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);episodes=root/'episodes.npz';output=root/'report.json'
                data=self.data()
                if mismatch:data.obs[0,1,0]=5.
                save_episodes(episodes,data,dict(task='NeedleReach-v0',task_source='main',
                    entry_point='needle_reach:NeedleReach',rollouts=[dict(seed=3,success=True,**{'return':-1.})]))
                @contextlib.contextmanager
                def environment(*args,**kwargs):
                    code=0
                    try:yield Env()
                    except BaseException:
                        code=1
                        raise
                    finally:
                        self.assertTrue(output.is_file())
                        self.assertEqual(json.loads(output.read_text())['passed'],not mismatch)
                        raise SystemExit(code)
                with patch('sys.argv',['replay','--episodes',str(episodes),'--output',str(output)]), \
                     patch('surgical_sim.learning.environment.training_environment',environment), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:main()
                self.assertEqual(error.exception.code,int(mismatch))

    def test_done_mismatch_fails_even_with_identical_states(self):
        data=self.data();data.dones[0,1,0]=False
        result=replay_episode(Env(),data,0,3)
        self.assertFalse(result['passed']);self.assertFalse(result['done_flags_match'])


if __name__=='__main__':unittest.main()

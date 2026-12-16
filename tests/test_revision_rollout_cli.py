"""CLI revision selection, source reset and final-success semantics."""
import contextlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
from surgical_sim.cli import main


class RevisionRolloutCliTests(unittest.TestCase):
    def invoke(self,args,successes,*,tuple_oracle=False):
        obs={'observation':np.zeros(1)};cursor=[0]
        def step(action):
            self.assertEqual(np.shape(action),(3,));i=cursor[0];cursor[0]+=1
            return obs,0 if successes[i] else -1,i==len(successes)-1,{'is_success':successes[i]}
        env=SimpleNamespace(max_episode_steps=len(successes),action_space=SimpleNamespace(shape=(3,)),
            _get_obs=lambda:obs,reset=Mock(return_value=obs),close=Mock(),step=step,
            get_oracle_action=lambda obs:(np.zeros(3),7) if tuple_oracle else np.zeros(3))
        output=io.StringIO();code=0
        with patch('sys.argv',['surgical-sim','rollout',*args]),patch('surgical_sim.envs.make',return_value=env) as make,contextlib.redirect_stdout(output):
            try:main()
            except SystemExit as error:code=error.code
        env.close.assert_called_once()
        return json.loads(output.getvalue()),code,env,make

    def test_dev_full_horizon_rejects_transient_success(self):
        report,code,env,make=self.invoke(['ECMReach-v0','--source','dev','--experimental','--reset','--full-horizon','--seed','3'],[False,True,False],tuple_oracle=True)
        make.assert_called_once_with('ECMReach-v0',source='dev',allow_experimental=True,seed=3)
        env.reset.assert_called_once_with(seed=3)
        self.assertEqual(code,1);self.assertFalse(report['success'])
        self.assertEqual(report['first_success_step'],2);self.assertTrue(report['horizon_completed'])
        self.assertEqual(report['source'],'dev');self.assertTrue(report['candidate'])

    def test_original_default_stops_on_success_without_reset(self):
        report,code,env,make=self.invoke(['ECMReach-v0'],[False,True,False])
        make.assert_called_once_with('ECMReach-v0',allow_experimental=False,seed=0)
        env.reset.assert_not_called();self.assertEqual(code,0)
        self.assertEqual(report['source'],'main');self.assertFalse(report['candidate'])
        self.assertEqual(report['steps'],2);self.assertFalse(report['horizon_completed'])

    def test_missing_dev_entry_rejected_before_simulator_import(self):
        with patch('sys.argv',['surgical-sim','rollout','NeedleReach-v0','--source','dev','--experimental']),patch('surgical_sim.envs.make') as make,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:main()
            self.assertEqual(error.exception.code,2);make.assert_not_called()


if __name__=='__main__':unittest.main()

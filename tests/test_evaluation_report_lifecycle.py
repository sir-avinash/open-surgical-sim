"""Evaluation evidence must be durable before Isaac closes the process."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import torch
import numpy as np
from surgical_sim.learning.episodes import load_episodes
from surgical_sim.learning.checkpoint import FORMAT
from scripts.evaluate_surrol import main


class EvaluationReportLifecycleTests(unittest.TestCase):
    def test_episode_output_rejected_before_checkpoint_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);existing=root/'existing.npz';existing.write_bytes(b'preserve')
            for destination in (existing,root/'report.json'):
                with self.subTest(destination=destination), \
                     patch('sys.argv',['evaluate','--checkpoint','missing.pt','--task','NeedleReach-v0',
                         '--source','main','--seeds','7','--output',str(root/'report.json'),
                         '--episodes-output',str(destination)]), \
                     patch('torch.load') as load, contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:main()
                    self.assertEqual(error.exception.code,2);load.assert_not_called()
            self.assertEqual(existing.read_bytes(),b'preserve')

    def test_report_precedes_process_terminating_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=root/'agent.pt';output=root/'report.json';episodes_path=root/'episodes.npz'
            identity={'task':'NeedleReach-v0','source':'main','entry_point':'needle_reach:NeedleReach'}
            torch.save({'format':FORMAT,'metadata':{'environment':identity},
                        'algorithm':'BC','config':{'name':'BC','device':'cpu'},'step':42},checkpoint)
            agent=Mock();agent.state_dict.return_value={'weight':torch.tensor([1.,2.])}
            @contextlib.contextmanager
            def environment(*args,**kwargs):
                try:yield Mock()
                finally:
                    self.assertTrue(output.is_file(),'Report was not saved before app shutdown')
                    self.assertTrue(episodes_path.is_file(),'Episode data was not saved before app shutdown')
                    raise SystemExit(0)
            episode=dict(obs=np.zeros((1,3,4)),ag=np.zeros((1,3,3)),g=np.zeros((1,2,3)),
                         actions=np.zeros((1,2,2)),dones=np.array([[[0],[1]]]))
            statuses=[{'seed':7,'success':True},{'seed':8,'success':False}]
            with patch('sys.argv',['evaluate','--checkpoint',str(checkpoint),'--task','NeedleReach-v0',
                                  '--source','main','--seeds','7','8','--output',str(output),'--episodes-output',str(episodes_path)]), \
                 patch('surgical_sim.learning.environment.training_environment',environment), \
                 patch('surgical_sim.learning.make_agent',return_value=agent), \
                 patch('surgical_sim.learning.checkpoint.load_checkpoint'), \
                 patch('surgical_sim.learning.episodes.collect_episode',side_effect=[(episode,s) for s in statuses]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as error:main()
            self.assertEqual(error.exception.code,0)
            report=json.loads(output.read_text())
            self.assertTrue(report['weights_unchanged']);self.assertEqual(report['success_rate'],.5)
            self.assertEqual(report['evaluation'],statuses)
            data,metadata=load_episodes(episodes_path)
            self.assertEqual(data.actions.shape,(2,2,2))
            self.assertEqual(metadata['rollouts'],statuses)
            self.assertEqual(metadata['checkpoint_sha256'],report['checkpoint_sha256'])
            self.assertFalse(metadata['noise'])


if __name__=='__main__':unittest.main()

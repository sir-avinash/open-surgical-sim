import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from surgical_sim.learning.episodes import save_episodes,load_episodes
from scripts.train_surrol import main


class TrainingProvenanceTests(unittest.TestCase):


    def test_loaded_demonstration_metadata_is_preserved(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);input_path=root/'input.npz';out=root/'out'
            batch={'obs':np.zeros((1,4,7)),'ag':np.zeros((1,4,3)),
                   'g':np.zeros((1,3,3)),'actions':np.zeros((1,3,5)),'dones':np.zeros((1,3,1))}
            metadata={'task':'NeedleReach-v0','source':'external measured run',
                      'rollouts':[{'seed':41,'success':True}],'custom':{'calibration':'retained'}}
            save_episodes(input_path,batch,metadata)
            agent=SimpleNamespace(source_config={})
            session=Mock();session.train_episode.return_value={'steps':3}
            env=Mock()
            args=['train_surrol','--demonstrations',str(input_path),'--output',str(out),'--episodes','1']
            with patch('sys.argv',args),patch('surgical_sim.envs.make',return_value=env),patch('surgical_sim.learning.make_agent',return_value=agent),patch('surgical_sim.learning.training.TrainingSession',return_value=session),patch('surgical_sim.learning.episodes.collect_episode',return_value=(batch,{'success':False})),contextlib.redirect_stdout(io.StringIO()):
                main()
            restored,actual=load_episodes(out/'demonstrations.npz')
            self.assertEqual(actual,metadata)
            for key in batch:np.testing.assert_array_equal(restored[key],batch[key])
            report=json.loads((out/'report.json').read_text())
            self.assertEqual(report['demonstration_metadata'],metadata)
            self.assertEqual(report['demonstrations'],metadata['rollouts'])
            env.close.assert_called_once()


if __name__=='__main__':unittest.main()

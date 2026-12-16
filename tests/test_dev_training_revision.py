"""Keep same-shaped task revisions distinct in demonstrations and checkpoints."""
import tempfile
from pathlib import Path
from unittest.mock import Mock,patch
import unittest
import numpy as np
import torch
from scripts.train_surrol import validate_demo_revision
from surgical_sim.learning.environment import training_environment
from surgical_sim.learning.checkpoint import save_checkpoint,load_checkpoint
from surgical_sim.learning import make_agent
from tests.learning_helpers import toy_env,overrides


class DevTrainingRevisionTests(unittest.TestCase):
    def test_demo_revision_and_legacy_metadata(self):
        validate_demo_revision({'task':'ECMReach-v0'},'ECMReach-v0','main')
        validate_demo_revision({'task':'ECMReach-v0','task_source':'dev'},'ECMReach-v0','dev',explicit=True)
        for metadata,explicit in [({'task':'ECMReach-v0'},True),
                ({'task':'ECMReach-v0','task_source':'main'},True),
                ({'task':'ECMReach-v0','task_source':'main'},False),
                ({'task':'NeedleReachRL-v0','task_source':'dev'},True)]:
            with self.assertRaises(ValueError):validate_demo_revision(metadata,'ECMReach-v0','dev',explicit=explicit)

    def test_dev_stub_does_not_start_main_isaac_renderer(self):
        env=Mock()
        with patch('surgical_sim.envs.make',return_value=env) as factory,patch('surgical_sim.learning.environment._start_isaac') as start:
            with training_environment('StaticTrack-v0',source='dev',experimental=True,seed=5) as actual:
                self.assertIs(actual,env)
            factory.assert_called_once_with('StaticTrack-v0',source='dev',allow_experimental=True,seed=5)
            start.assert_not_called();env.close.assert_called_once()
        with self.assertRaises(ValueError):
            with training_environment('ActiveTrack-v0',source='dev',experimental=True):pass

    def test_revision_mismatch_rejected_before_checkpoint_mutation(self):
        torch.set_num_threads(1)
        original=make_agent('BC',toy_env(),**overrides('BC'))
        restored=make_agent('BC',toy_env(),**overrides('BC'))
        identity={'task':'ECMReach-v0','source':'dev','entry_point':'dev_ecm_reach:DevECMReach'}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'agent.pt'
            save_checkpoint(path,original,metadata={'environment':identity})
            before={key:value.clone() for key,value in restored.state_dict().items()}
            rng=torch.get_rng_state().clone();np_rng=np.random.get_state()
            with self.assertRaisesRegex(ValueError,'environment identity'):
                load_checkpoint(path,restored,expected_environment={**identity,'source':'main'})
            for key,value in restored.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
            torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
            np.testing.assert_array_equal(np.random.get_state()[1],np_rng[1])
            load_checkpoint(path,restored,expected_environment=identity)
            for key,value in restored.state_dict().items():torch.testing.assert_close(value,original.state_dict()[key],rtol=0,atol=0)
            save_checkpoint(path,original)
            with self.assertRaisesRegex(ValueError,'environment identity'):
                load_checkpoint(path,restored,expected_environment=identity)


if __name__=='__main__':unittest.main()

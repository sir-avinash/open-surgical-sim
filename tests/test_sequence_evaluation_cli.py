import contextlib
import io
import unittest
from unittest.mock import Mock,patch
from scripts.evaluate_surrol_sequence import SeededReset,main


class SequenceEvaluationCliTests(unittest.TestCase):
    def test_seeded_adapter_delegates_without_owning_environment(self):
        env=Mock();env.action_space=object();env.reset.return_value={'observation':3}
        proxy=SeededReset(env,19)
        self.assertEqual(proxy.reset(),{'observation':3})
        env.reset.assert_called_once_with(seed=19)
        self.assertIs(proxy.action_space,env.action_space)
        proxy.step([.1]);env.step.assert_called_once_with([.1])
    def test_revision_mismatch_rejected_before_environment_start(self):
        with patch('sys.argv',['evaluate','--policy','unused.pt','--task','ECMReach-v0',
                 '--source','dev','--seeds','1','--output','unused.json']), \
             patch('surgical_sim.learning.sequence.policy_bundle.load_policy',return_value=(None,None,{'task':'ECMReach-v0','task_source':'main'})), \
             patch('surgical_sim.learning.environment.training_environment') as environment, \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:main()
        self.assertEqual(error.exception.code,2);environment.assert_not_called()


if __name__=='__main__':unittest.main()

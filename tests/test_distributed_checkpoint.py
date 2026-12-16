"""Checkpoint preflight must preserve state and reject incomplete publications."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from surgical_sim.learning import make_agent
from surgical_sim.learning.training import TrainingSession
from surgical_sim.learning.distributed_checkpoint import load_distributed, save_distributed, FORMAT
from tests.learning_helpers import toy_env, episodes, overrides


class DistributedCheckpointTests(unittest.TestCase):
    def session(self):
        env = toy_env()
        session = TrainingSession(env, make_agent('BC', env, **overrides('BC')), episodes(),
                                  capacity=120, batch_size=4, environment_identity={'source': 'dev'})
        session.rank = 0
        session.workers = 2
        session.rounds = 0
        session.comm = SimpleNamespace(allgather=lambda error: [error, None])
        return session

    def test_preflight_does_not_restore_any_state(self):
        a = self.session()
        b = self.session()
        a.steps = 12
        a.episodes = 2
        with tempfile.TemporaryDirectory() as directory:
            a.save(directory)
            model = {key: value.clone() for key, value in b.agent.state_dict().items()}
            replay = {key: value.copy() for key, value in b.replay.buffers.items()}
            rng = torch.get_rng_state().clone()
            np_rng = np.random.get_state()
            result = b.load(directory, validate_only=True)
            self.assertEqual(result['step'], 12)
            self.assertEqual(b.steps, 0)
            self.assertEqual(b.episodes, 0)
            for key, value in model.items():
                self.assertTrue(torch.equal(value, b.agent.state_dict()[key]))
            for key, value in replay.items():
                np.testing.assert_array_equal(value, b.replay.buffers[key])
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for old, new in zip(np_rng, np.random.get_state()):
                np.testing.assert_array_equal(old, new)

    def test_missing_manifest_and_worker_identity_rejected(self):
        session = self.session()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(TrainingSession, 'load') as load:
                with self.assertRaisesRegex(RuntimeError, 'manifest'):
                    load_distributed(session, directory)
                path = Path(directory) / 'manifest.json'
                path.write_text(json.dumps({'format': FORMAT, 'workers': 3}))
                with self.assertRaisesRegex(RuntimeError, 'worker count'):
                    load_distributed(session, directory)
                path.write_text(json.dumps({'format': FORMAT, 'workers': 2, 'environment': {'source': 'main'}}))
                with self.assertRaisesRegex(RuntimeError, 'environment'):
                    load_distributed(session, directory)
                load.assert_not_called()

    def test_save_refuses_to_replace_existing_checkpoint(self):
        session = self.session()
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'keep'
            marker.write_text('existing')
            with self.assertRaisesRegex(RuntimeError, 'new checkpoint directory'):
                save_distributed(session, directory)
            self.assertEqual(marker.read_text(), 'existing')


if __name__ == '__main__':
    unittest.main()

"""Reject incompatible or absent Dev tasks before training side effects."""
import contextlib
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from scripts import train_surrol_mpi,train_surrol_sequence


class DevLearningCliTests(unittest.TestCase):
    def test_mpi_existing_checkpoint_does_not_overwrite_report(self):
        mpi=SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_rank=lambda:0,Get_size=lambda:2)))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'checkpoint').mkdir()
            report=Path(directory)/'report.json';report.write_text('existing report')
            args=['train','--demonstrations','missing.npz','--rounds','1','--output',directory]
            with patch.object(sys,'argv',args),patch.dict(sys.modules,{'mpi4py':mpi}),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:train_surrol_mpi.main()
                self.assertEqual(error.exception.code,2)
            self.assertEqual(report.read_text(),'existing report')

    def test_source_and_goal_contract_guards_precede_environment_creation(self):
        mpi=SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_rank=lambda:0,Get_size=lambda:2)))
        for runner,extra in [(train_surrol_mpi.main,['--rounds','1']), (train_surrol_sequence.main,[])]:
            for task in ('NeedleReach-v0','ActiveTrack-v0'):
                with self.subTest(runner=runner.__module__,task=task):
                    args=['train','--task',task,'--source','dev','--experimental',
                          '--demonstrations','does-not-exist.npz','--output','/tmp/unused-dev-cli-test',*extra]
                    with patch.object(sys,'argv',args),patch.dict(sys.modules,{'mpi4py':mpi}),\
                            patch('surgical_sim.envs.make') as make,contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as error:runner()
                        self.assertEqual(error.exception.code,2);make.assert_not_called()


if __name__=='__main__':unittest.main()

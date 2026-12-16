import contextlib
import io
import unittest
from unittest.mock import patch
from surgical_sim.cli import main


class CommandHelpTests(unittest.TestCase):
    def test_nested_help_belongs_to_selected_command(self):
        for command,option in [('tasks','--families'),('rollout','--full-horizon'),
                               ('assets','surgical-sim assets')]:
            out=io.StringIO()
            with self.subTest(command=command),patch('sys.argv',['surgical-sim',command,'--help']),contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit) as error:main()
                self.assertEqual(error.exception.code,0)
                self.assertIn(option,out.getvalue())
                self.assertIn('surgical-sim '+command,out.getvalue())

    def test_assets_rejects_unknown_options_before_verifying_files(self):
        with patch('sys.argv',['surgical-sim','assets','--unknown']),patch('surgical_sim.assets.verify') as verify,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:main()
            self.assertEqual(error.exception.code,2)
            verify.assert_not_called()

    def test_replay_receives_its_help_flag(self):
        with patch('sys.argv',['surgical-sim','pick-place-full','--help']),patch('surgical_sim.pick_place_full_replay.main') as replay:
            main()
        replay.assert_called_once_with(['--help'])

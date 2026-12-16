import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.match_board_replay import load_trace,main


class MatchBoardReplayTests(unittest.TestCase):

    def test_invalid_trace_rejected_before_physics(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bad.json';out=Path(directory)/'out.json'
            path.write_text(json.dumps([{'action':[0]*5},{'action':[0]*4}]))
            with patch('surgical_sim.envs.match_board_interactive.MatchBoard') as constructor,contextlib.redirect_stderr(io.StringIO()):
                for extra in (['--trace',str(path)],['--variant','haptic'],['--variant','full-dof'],['--variant','full-haptic'],['--steps','0']):
                    with self.assertRaises(SystemExit) as caught:main(['--steps','2','--output',str(out),*extra])
                    self.assertEqual(caught.exception.code,2);constructor.assert_not_called()
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):load_trace(path,'rl',1)

    def test_cli_dispatch(self):
        from surgical_sim.cli import main as cli
        with patch('sys.argv',['surgical-sim','match-board','--steps','1','--output','out.json']),patch('surgical_sim.match_board_replay.main') as replay:
            cli()
        replay.assert_called_once_with(['--steps','1','--output','out.json'])


if __name__=='__main__':unittest.main()

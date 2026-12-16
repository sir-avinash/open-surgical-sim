import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.peg_board_org_replay import load_trace,main


class PegBoardOrgReplayTests(unittest.TestCase):

    def test_invalid_rows_and_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json'
            for value in ([0]*4,[0,0,float('nan'),0,0],[0,0,0,1e40,0]):
                path.write_text(json.dumps([{'device_sample':value}]))
                with self.assertRaises(ValueError):load_trace(path,'haptic',1)
            path.write_text(json.dumps([{'action':[0]*5}]))
            for variant,steps in (('bad',1),('original',0),('original',-1),('original',2),('haptic',1)):
                with self.assertRaises(ValueError):load_trace(path,variant,steps)
            path.write_text(json.dumps([{'action':[0]*5,'extra':1}]))
            with self.assertRaises(ValueError):load_trace(path,'original',1)

    def test_invalid_later_row_rejected_before_newton(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json';out=Path(directory)/'out.json'
            path.write_text(json.dumps([{'action':[0]*5},{'action':[0]*4}]))
            with patch('surgical_sim.envs.peg_board_org.PegBoard') as constructor,contextlib.redirect_stderr(io.StringIO()):
                for extra in (['--trace',str(path)],['--variant','haptic'],['--target-index','5']):
                    with self.assertRaises(SystemExit) as caught:main(['--target-index','3','--steps','2','--output',str(out),*extra])
                    self.assertEqual(caught.exception.code,2);constructor.assert_not_called()
            self.assertFalse(out.exists())

    def test_cli_routes_arguments(self):
        from surgical_sim.cli import main as cli_main
        with patch('sys.argv',['surgical-sim','peg-board-org','--target-index','4','--steps','2','--output','out.json']),patch('surgical_sim.peg_board_org_replay.main') as replay:
            cli_main()
        replay.assert_called_once_with(['--target-index','4','--steps','2','--output','out.json'])


if __name__=='__main__':unittest.main()

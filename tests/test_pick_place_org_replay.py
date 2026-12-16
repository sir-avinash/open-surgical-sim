import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.pick_place_org_replay import load_trace,main


class OrgReplayTests(unittest.TestCase):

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
            with patch('surgical_sim.envs.pick_place_org.PickAndPlace') as constructor,contextlib.redirect_stderr(io.StringIO()):
                for extra in (['--trace',str(path)],['--variant','haptic']):
                    with self.assertRaises(SystemExit) as caught:main(['--steps','2','--output',str(out),*extra])
                    self.assertEqual(caught.exception.code,2);constructor.assert_not_called()
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()

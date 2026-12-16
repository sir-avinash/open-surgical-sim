import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.peg_board_full_replay import load_trace,main


class PegBoardFullReplayTests(unittest.TestCase):
    def test_shapes_rotations_and_budgets(self):
        base={side+'_'+name:value for side in ('right','left')
              for name,value in (('action',[.1,0,0,.3]),('orientation',np.eye(3).tolist()))}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json';path.write_text(json.dumps([base]))
            actual=load_trace(path,1)[0]
            for key,value in base.items():np.testing.assert_array_equal(actual[key],value)
            for steps in (0,-1,2):
                with self.assertRaises(ValueError):load_trace(path,steps)
            for invalid in ({**base,'right_action':[0]*5},{**base,'left_orientation':np.zeros((3,3)).tolist()},
                            {**base,'right_orientation':np.diag([-1,1,1]).tolist()},
                            {**base,'left_action':[0,0,float('nan'),0]},{**base,'extra':1},{}):
                path.write_text(json.dumps([invalid]))
                with self.assertRaises(ValueError):load_trace(path,1)

    def test_bad_later_row_or_target_rejected_before_newton(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json';output=Path(directory)/'report.json'
            rows=json.loads(Path('examples/peg-board-full/target-3.json').read_text());rows[1]['left_orientation']=[[0]*3]*3
            path.write_text(json.dumps(rows))
            with patch('surgical_sim.envs.peg_board_full.BiPegBoardFullDof') as constructor,contextlib.redirect_stderr(io.StringIO()):
                for target in ('3','5'):
                    with self.assertRaises(SystemExit) as caught:
                        main(['--target-index',target,'--steps','2','--trace',str(path),'--output',str(output)])
                    self.assertEqual(caught.exception.code,2);constructor.assert_not_called()
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()

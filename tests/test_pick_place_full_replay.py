import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.pick_place_full_replay import load_trace,main


class FullReplayTests(unittest.TestCase):
    def test_trace_shapes_rotations_and_device_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json'
            base={'action':[.1,0,0,.3],'orientation':np.eye(3).tolist()}
            path.write_text(json.dumps([base]))
            full=load_trace(path,'full-dof',1)[0]
            np.testing.assert_array_equal(full['action'],base['action'])
            sample=[.1,.2,.3,.4,2];haptic={**base,'device_sample':sample}
            path.write_text(json.dumps([haptic]));actual=load_trace(path,'haptic',1)[0]
            self.assertEqual(actual['device_sample'].dtype,np.float32)
            np.testing.assert_array_equal(actual['device_sample'],np.asarray(sample,dtype=np.float32))
            for row in ({**base,'action':[0]*5},{**base,'orientation':np.diag([-1,1,1]).tolist()},
                        {**base,'orientation':np.zeros((3,3)).tolist()},{**base,'action':[0,0,float('nan'),0]},
                        {**base,'extra':0},{}):
                path.write_text(json.dumps([row]))
                with self.assertRaises(ValueError):load_trace(path,'full-dof',1)
            path.write_text(json.dumps([{**haptic,'device_sample':[0,0,0,1e40,0]}]))
            with self.assertRaises(ValueError):load_trace(path,'haptic',1)
            path.write_text(json.dumps([base]))
            for variant,steps in (('bad',1),('full-dof',0),('full-dof',2)):
                with self.assertRaises(ValueError):load_trace(path,variant,steps)

    def test_all_requested_rows_are_checked_before_constructing_newton(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json';output=Path(directory)/'out.json'
            base={'action':[0,0,0,.3],'orientation':np.eye(3).tolist()}
            path.write_text(json.dumps([base,{**base,'orientation':np.zeros((3,3)).tolist()}]))
            with patch('surgical_sim.envs.pick_place_full.PickAndPlaceFullDof') as constructor,contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:main(['--steps','2','--trace',str(path),'--output',str(output)])
                self.assertEqual(result.exception.code,2);constructor.assert_not_called()
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()

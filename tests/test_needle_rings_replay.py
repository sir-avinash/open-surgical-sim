import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.needle_rings_replay import load_trace,main


class ReplayInputTests(unittest.TestCase):
    def test_later_invalid_command_rejected_before_constructing_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            trace=Path(directory)/'input.json'
            row={'right_action':[0]*4,'left_action':[0]*4,
                 'right_orientation':np.eye(3).tolist(),'left_orientation':np.eye(3).tolist()}
            invalid=dict(row,left_orientation=np.zeros((3,3)).tolist())
            trace.write_text(json.dumps([row,invalid]))
            with patch('surgical_sim.envs.needle_rings_full_dof.NeedleRingsFullDof') as constructor:
                with self.assertRaises(SystemExit):main(['--variant','full-dof','--steps','2','--trace',str(trace),'--output',str(Path(directory)/'report.json')])
                constructor.assert_not_called()
            self.assertFalse((Path(directory)/'report.json').exists())

    def test_haptic_samples_and_explicit_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            trace=Path(directory)/'input.json'
            row={'right':[1,2,3,.1,2],'left':[4,5,6,.2,1]}
            trace.write_text(json.dumps([row]))
            result=load_trace(trace,'haptic',1)
            np.testing.assert_array_equal(result[0]['right'],np.asarray(row['right'],dtype=np.float32))
            with self.assertRaises(ValueError):load_trace(trace,'haptic',2)
            trace.write_text(json.dumps([dict(row,left=[0,0,0,float('nan'),0])]))
            with self.assertRaises(ValueError):load_trace(trace,'haptic',1)
            trace.write_text(json.dumps([dict(row,left=[1e100,0,0,0,0])]))
            with self.assertRaises(ValueError):load_trace(trace,'haptic',1)


if __name__=='__main__':unittest.main()

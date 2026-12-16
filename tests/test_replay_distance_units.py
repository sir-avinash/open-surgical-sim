"""Replay reports must distinguish enlarged source coordinates from SI distance."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np


class ReplayDistanceTests(unittest.TestCase):
    def test_scaled_goal_distance_across_replay_entrypoints(self):
        cases=[('needle_rings','needle_rings.NeedleRings',[]),
               ('pick_place_org','pick_place_org.PickAndPlace',[]),
               ('peg_board_org','peg_board_org.PegBoard',['--target-index','3']),
               ('pick_place_full','pick_place_full.PickAndPlaceFullDof',[])]
        for module,constructor,extra in cases:
            with self.subTest(module=module),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);out=root/'report.json'
                obs={'observation':np.zeros(35),'achieved_goal':np.array([.03,.04,0.]),'desired_goal':np.zeros(3)}
                env=Mock(SCALING=5.)
                env._get_obs.return_value=obs
                env.get_oracle_action.return_value=np.zeros(10 if module=='needle_rings' else 5)
                env.step.return_value=env.step_matrix.return_value=(obs,-1.,True,{'is_success':False})
                env.robot.state.body_q.numpy.return_value=np.zeros((1,7))
                env.robot.state.body_qd.numpy.return_value=np.zeros((1,6))
                env.attachment.activated=-1;env.attachment.constraint_id=None
                args=['--steps','1','--output',str(out),*extra]
                if module=='pick_place_full':
                    trace=root/'trace.json'
                    trace.write_text(json.dumps([{'action':[0,0,0,1],'orientation':np.eye(3).tolist()}]))
                    args+=['--trace',str(trace)]
                with patch('surgical_sim.envs.'+constructor,return_value=env),contextlib.redirect_stdout(io.StringIO()):
                    importlib.import_module('surgical_sim.'+module+'_replay').main(args)
                row=json.loads(out.read_text())['rows'][0]
                self.assertAlmostEqual(row['goal_error_task_units'],.05)
                self.assertAlmostEqual(row['goal_error_m'],.01)
                env.close.assert_called_once()


if __name__=='__main__':unittest.main()

import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.envs.dev_peg_transfer import DevPegTransfer


class DevPegTests(unittest.TestCase):

    def test_synthetic_other_block_contact_preserves_source_frame_child_mismatch(self):
        env=DevPegTransfer(seed=0)
        try:
            other=(env.target_block+1)%4;source_id=other+6
            env._contacts_by_source_id=lambda:([source_id],[source_id])
            before=env.robot.state.body_q.numpy().copy()
            env._before_step([0,0,0,0,-1]);env._step_callback()
            weld=env._contact_constraint
            self.assertEqual(weld.child,env.needle_bodies['baseLink'])
            self.assertEqual(weld.max_force,30.)
            self.assertEqual(env.grasp_events[-1]['frame_source_id'],source_id)
            self.assertEqual(env.grasp_events[-1]['child_source_id'],env.target_block+6)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertGreater(np.linalg.norm(weld.offset),0.)
            env._contacts_by_source_id=lambda:([source_id],[])
            env._step_callback()
            self.assertIsNone(env._contact_constraint);self.assertFalse(weld.active)
        finally:env.close()


if __name__=='__main__':unittest.main()

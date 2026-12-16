"""Dev paired scene and source interface tests; no rendered-image claims."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import newton
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.dev_bipeg_transfer import DevBiPegTransfer
from surgical_sim.backends.contact_geometry import offset_contact


class DevBiPegTests(unittest.TestCase):


    def test_rl2_action_rate_and_no_command_recording(self):
        env=DevBiPegTransfer(seed=0);captured=[]
        try:
            def inverse(link,target,active,seed):
                captured.append(target.copy());return {'success':True,'positions':{},'position_error':0.}
            action=np.array([0,0,0,2.,.5,0,0,0,-2.,-.5])
            with patch.object(env.pair.kinematics[0],'inverse',side_effect=inverse),patch.object(env.pair.kinematics[1],'inverse',side_effect=inverse):
                env._set_action(action)
            for arm,prefix in enumerate(env.pair.prefixes):
                before=Rotation.from_quat(env.robot.link_pose(prefix+'_tool_yaw_link')[3:]).as_euler('xyz')[2]
                after=Rotation.from_matrix(captured[arm][:3,:3]).as_euler('xyz')[2]
                self.assertAlmostEqual((after-before+np.pi)%(2*np.pi)-np.pi,np.deg2rad(40 if arm==0 else -40),places=12)
            self.assertEqual(env.pair.psm_1_matrices,[]);self.assertEqual(env.pair.psm_2_matrices,[])
        finally:env.close()

    def test_both_owner_frames_retain_source_child_mismatch_and_release(self):
        env=DevBiPegTransfer(seed=0)
        try:
            for arm in (0,1):
                frame_id=7+(env.target_block+1)%6;env._activated=arm
                env._contacts_by_source_id=lambda which:[[frame_id],[frame_id]]
                before=env.robot.state.body_q.numpy().copy();env._step_callback()
                attachment=env._contact_constraint;event=env.grasp_events[-1]
                self.assertEqual(attachment.parent,env.robot.bodies[env.pair.prefixes[arm]+'_tool_yaw_link'])
                self.assertEqual(attachment.child,env.needle_bodies['baseLink']);self.assertEqual(attachment.max_force,30.)
                self.assertEqual(event['frame_source_id'],frame_id);self.assertEqual(event['child_source_id'],7+env.target_block)
                np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
                env._contacts_by_source_id=lambda which:[[frame_id],[]]
                env._step_callback();self.assertEqual(env._activated,-1);self.assertFalse(attachment.active)
        finally:env.close()


if __name__=='__main__':unittest.main()

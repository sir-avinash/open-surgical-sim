"""Dev paired control records, unclipped commands and physical motor behavior."""
import unittest
from unittest.mock import patch
import numpy as np
from surgical_sim.robots.dev_psm_pair import DevRLPsmPair


class DevPsmPairTests(unittest.TestCase):
    def test_recorded_commands_match_both_fk_frames_without_stepping(self):
        pair=DevRLPsmPair();robot=pair.robot
        action=np.array([.01,0,0,.1,.8,-.01,0,0,-.1,-.8]);saved=action.copy()
        before=robot.state.body_q.numpy().copy();pair.apply_action(action)
        np.testing.assert_array_equal(action,saved);np.testing.assert_array_equal(robot.state.body_q.numpy(),before)
        self.assertEqual(pair.psm_1_jaw,[.8]);self.assertEqual(pair.psm_2_jaw,[-.8])
        for arm,prefix in enumerate(pair.prefixes):
            recorded=getattr(pair,f'psm_{arm+1}_matrices')[0].copy();recorded[:3,3]*=pair.scale
            tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
            world=pair.kinematics[arm].forward({})['psm_remote_center_link']@recorded@np.linalg.inv(tool)
            values={name:robot.target[robot.coordinates[name.replace('psm_',prefix+'_',1)]] for name in pair.active}
            actual=pair.kinematics[arm].forward(values)['psm_tool_yaw_link']
            np.testing.assert_allclose(actual,world,atol=1e-5,rtol=0)
        for _ in range(24):robot.step()
        self.assertGreater(np.max(np.abs(robot.state.body_q.numpy()-before)),1e-5)
        other=DevRLPsmPair();self.assertEqual(other.psm_1_matrices,[])
        self.assertIsNot(other.psm_1_matrices,pair.psm_1_matrices)

    def test_direct_actions_are_unclipped_and_failures_leave_records_unchanged(self):
        pair=DevRLPsmPair();captured=[]
        def inverse(link,target,active,seed):
            captured.append(target.copy());return {'success':True,'positions':{},'position_error':0.}
        action=np.array([0,0,0,2.,.75,0,0,0,-2.,-.25])
        with patch.object(pair.kinematics[0],'inverse',side_effect=inverse),patch.object(pair.kinematics[1],'inverse',side_effect=inverse):
            pair.apply_action(action)
        for arm in range(2):
            pose=pair.robot.link_pose(pair.prefixes[arm]+'_tool_yaw_link')
            from scipy.spatial.transform import Rotation
            before=Rotation.from_quat(pose[3:]).as_euler('xyz')[2]
            after=Rotation.from_matrix(captured[arm][:3,:3]).as_euler('xyz')[2]
            np.testing.assert_allclose((after-before+np.pi)%(2*np.pi)-np.pi,np.deg2rad(60 if arm==0 else -60),atol=1e-12)
        before=pair.robot.target.copy()
        with patch.object(pair.kinematics[1],'inverse',return_value={'success':False}):
            with self.assertRaises(RuntimeError):pair.apply_action(np.zeros(10))
        np.testing.assert_array_equal(pair.robot.target,before)
        self.assertEqual(len(pair.psm_1_matrices),1);self.assertEqual(len(pair.psm_2_matrices),1)
        for bad in (np.zeros(9),np.full(10,np.nan)):
            with self.assertRaises(ValueError):pair.apply_action(bad)


if __name__=='__main__':unittest.main()

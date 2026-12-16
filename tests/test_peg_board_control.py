from unittest.mock import patch
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.peg_board_scene import PegBoardScene


class PegBoardControlTests(unittest.TestCase):
    def test_reset_targets_and_atomic_action_dispatch(self):
        env=PegBoardScene(seed=0)
        try:
            r=env.robot
            for arm,prefix in enumerate(('psm','psm2')):
                pose=r.link_pose(prefix+'_tool_yaw_link');target=env.initial_targets[arm]
                self.assertLess(np.linalg.norm(pose[:3]-target[:3,3]),2e-6)
                self.assertLess((Rotation.from_matrix(target[:3,:3]).inv()*Rotation.from_quat(pose[3:])).magnitude(),2e-6)
            before=r.state.body_q.numpy().copy();initial=r.target.copy()
            action=np.array([.02,0,-.02,.1,.5,.02,0,-.02,-.1,.5]);saved=action.copy()
            with patch.object(env.kinematics[1],'inverse',return_value={'success':False}):
                with self.assertRaisesRegex(RuntimeError,'arm 2 action IK failed'):env.command_action(action)
            np.testing.assert_array_equal(r.target,initial);np.testing.assert_array_equal(r.state.body_q.numpy(),before)
            result=env.command_action(action)
            self.assertTrue(all(x['success'] for x in result))
            np.testing.assert_array_equal(action,saved);np.testing.assert_array_equal(r.state.body_q.numpy(),before)
            for prefix in ('psm','psm2'):
                self.assertAlmostEqual(r.target[r.coordinates[prefix+'_tool_gripper1_joint']],-np.deg2rad(20))
                self.assertAlmostEqual(r.target[r.coordinates[prefix+'_tool_gripper2_joint']],np.deg2rad(20))
            target=r.target.copy()
            for invalid in (np.zeros(9),np.zeros((10,1)),np.full(10,np.nan)):
                with self.assertRaises(ValueError):env.command_action(invalid)
            np.testing.assert_array_equal(r.target,target)
            env.reset_robots()
            np.testing.assert_allclose(r.target,initial,atol=1e-12)
        finally:env.close()


    def test_action_uses_source_scipy_euler_near_gimbal_lock(self):
        env=PegBoardScene(seed=0)
        try:
            angles=np.array([.3,np.pi/2-.0005,-.8])
            pose=np.r_[env.initial_targets[0][:3,3],Rotation.from_euler('xyz',angles).as_quat()]
            captured=[]
            def inverse(link,target,names,seed):
                captured.append(target.copy())
                return {'success':True,'positions':dict(zip(names,seed))}
            with patch.object(env.robot,'link_pose',return_value=pose), patch.object(env.kinematics[0],'inverse',side_effect=inverse), patch.object(env.kinematics[1],'inverse',side_effect=inverse):
                env.command_action(np.zeros(10))
            np.testing.assert_allclose(captured[0][:3,:3],Rotation.from_euler('xyz',[-np.pi/12,angles[1],-np.pi]).as_matrix(),atol=1e-12)
            np.testing.assert_allclose(captured[1][:3,:3],Rotation.from_euler('xyz',[-np.pi/2,0,angles[2]]).as_matrix(),atol=1e-12)
        finally:env.close()


if __name__=='__main__':unittest.main()

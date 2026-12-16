import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.peg_board_org_scene import PegBoardOrgScene


class PegBoardOrgSceneTests(unittest.TestCase):

    def test_single_arm_and_ecm_commands_are_atomic_and_physical(self):
        for variant in ('original','haptic'):
            scene=PegBoardOrgScene(variant=variant,target_index=3)
            try:
                initial=scene.robot.state.body_q.numpy().copy();targets=scene.robot.target.copy()
                before_eef=scene.robot.link_pose('psm_tool_yaw_link').copy()
                for action in (np.zeros(4),np.full(5,np.nan)):
                    with self.assertRaises(ValueError):scene.command_action(action)
                with self.assertRaises(NotImplementedError):scene.command_full_dof(np.zeros(4),np.eye(3))
                np.testing.assert_array_equal(scene.robot.target,targets)
                scene.command_action([.02,-.02,.02,.1,.3])
                np.testing.assert_array_equal(scene.robot.state.body_q.numpy(),initial)
                self.assertAlmostEqual(float(scene.robot.target[scene.robot.coordinates['psm_tool_gripper1_joint']]),-np.deg2rad(20),places=6)
                for name,index in scene.robot.coordinates.items():
                    if name.startswith('ecm_'):self.assertEqual(scene.robot.target[index],targets[index])
                commanded=scene.robot.target.copy();before_ecm=scene.robot.link_pose('ecm_end_link')[:3].copy()
                scene.command_ecm([.02,-.02,.01])
                for name,index in scene.robot.coordinates.items():
                    if name.startswith('psm_'):self.assertEqual(scene.robot.target[index],commanded[index])
                for _ in range(48):scene.robot.step()
                self.assertTrue(np.isfinite(scene.robot.state.body_q.numpy()).all())
                self.assertTrue(np.isfinite(scene.robot.state.body_qd.numpy()).all())
                self.assertGreater(np.linalg.norm(scene.robot.link_pose('ecm_end_link')[:3]-before_ecm),1e-5)
                after_eef=scene.robot.link_pose('psm_tool_yaw_link')
                self.assertGreater(np.linalg.norm(after_eef[:3]-before_eef[:3]),1e-5)
                self.assertGreater((Rotation.from_quat(before_eef[3:]).inv()*Rotation.from_quat(after_eef[3:])).magnitude(),1e-4)
                self.assertGreater(np.max(np.abs(scene.robot.state.body_q.numpy()-initial)),1e-5)
            finally:scene.close()


if __name__=='__main__':unittest.main()

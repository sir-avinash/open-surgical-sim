import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.peg_board_full_scene import PegBoardFullScene


class PegBoardFullSceneTests(unittest.TestCase):

    def test_matrix_and_ecm_control_are_atomic_and_physical(self):
        scene=PegBoardFullScene(target_index=3)
        try:
            tool=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
            rotations=[];eef_before=[]
            for prefix,kin in zip(('psm','psm2'),scene.kinematics):
                pose=scene.robot.link_pose(prefix+'_tool_yaw_link').copy();eef_before.append(pose)
                rcm=kin.forward({})['psm_remote_center_link'][:3,:3]
                rotations.append(rcm.T@Rotation.from_quat(pose[3:]).as_matrix()@tool@Rotation.from_euler('x',.03).as_matrix())
            state=scene.robot.state.body_q.numpy().copy();targets=scene.robot.target.copy()
            with self.assertRaises(ValueError):scene.command_full_dof([0,0,0,.3],rotations[0],[0,0,0,.4],np.zeros((3,3)))
            with self.assertRaises(NotImplementedError):scene.command_action(np.zeros(10))
            np.testing.assert_array_equal(scene.robot.target,targets)
            scene.command_full_dof([.02,-.02,.02,.3],rotations[0],[-.02,.02,.02,.4],rotations[1])
            np.testing.assert_array_equal(scene.robot.state.body_q.numpy(),state)
            for prefix,jaw in (('psm',-.15),('psm2',-.2)):
                self.assertAlmostEqual(float(scene.robot.target[scene.robot.coordinates[prefix+'_tool_gripper1_joint']]),jaw,places=6)
            for name,index in scene.robot.coordinates.items():
                if name.startswith('ecm_'):self.assertEqual(scene.robot.target[index],targets[index])
            targets=scene.robot.target.copy();ecm_before=scene.robot.link_pose('ecm_end_link')[:3].copy()
            scene.command_ecm([.02,-.02,.01])
            for name,index in scene.robot.coordinates.items():
                if name.startswith('psm'):self.assertEqual(scene.robot.target[index],targets[index])
            for _ in range(48):scene.robot.step()
            self.assertTrue(np.isfinite(scene.robot.state.body_q.numpy()).all())
            self.assertTrue(np.isfinite(scene.robot.state.body_qd.numpy()).all())
            self.assertGreater(np.linalg.norm(scene.robot.link_pose('ecm_end_link')[:3]-ecm_before),1e-5)
            for prefix,before in zip(('psm','psm2'),eef_before):
                after=scene.robot.link_pose(prefix+'_tool_yaw_link')
                self.assertGreater(np.linalg.norm(after[:3]-before[:3]),1e-5)
                self.assertGreater((Rotation.from_quat(before[3:]).inv()*Rotation.from_quat(after[3:])).magnitude(),1e-4)
        finally:scene.close()


if __name__=='__main__':unittest.main()

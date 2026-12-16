import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.needle_rings_scene import NeedleRingsScene


class NeedleRingsSceneTests(unittest.TestCase):
    def test_full_dof_targets_drive_continuous_jaws(self):
        scene=NeedleRingsScene()
        try:
            tool=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
            orientations=[]
            for prefix,kin in zip(('psm','psm2'),scene.kinematics):
                current=Rotation.from_quat(scene.robot.link_pose(prefix+'_tool_yaw_link')[3:]).as_matrix()
                rcm=kin.forward({})['psm_remote_center_link'][:3,:3]
                orientations.append(rcm.T@current@tool@Rotation.from_euler('x',.03).as_matrix())
            targets=scene.robot.target.copy();before=scene.robot.state.body_q.numpy().copy()
            with self.assertRaises(ValueError):scene.command_full_dof([0,0,0,.3],orientations[0],[0,0,0,-1],np.zeros((3,3)))
            np.testing.assert_array_equal(scene.robot.target,targets)
            scene.command_full_dof([.01,0,0,.3],orientations[0],[-.01,0,0,-1],orientations[1])
            np.testing.assert_array_equal(scene.robot.state.body_q.numpy(),before)
            q=scene.robot.coordinates
            self.assertAlmostEqual(float(scene.robot.target[q['psm_tool_gripper1_joint']]),-.15,places=6)
            self.assertAlmostEqual(float(scene.robot.target[q['psm2_tool_gripper1_joint']]),0.,places=6)
            for _ in range(48):scene.robot.step()
            self.assertTrue(np.isfinite(scene.robot.state.body_q.numpy()).all())
            self.assertTrue(np.isfinite(scene.robot.state.body_qd.numpy()).all())
            self.assertGreater(np.max(np.abs(scene.robot.state.body_q.numpy()-before)),1e-5)
        finally:scene.close()


if __name__=='__main__':unittest.main()

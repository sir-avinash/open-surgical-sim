import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.needle_rings_full_dof import FullDofAttachment,NeedleRingsFullDof


class FullDofRuntimeTests(unittest.TestCase):

    def test_activation_can_precede_common_contact_and_release_only_current(self):
        calls=[]
        port=FullDofAttachment(lambda *args:SimpleNamespace(release=lambda:calls.append('released')),lambda *args:None,[13,14],13)
        port.command(0,-1,[[13],[14]])
        self.assertEqual(port.activated,0)
        port.update(0,0,[[13],[14]]);self.assertIsNone(port.constraint_id)
        port.update(0,0,[[13],[13]]);port.release(0)
        port.command(1,-1,[[13],[13]]);port.update(0,0,[[13],[13]]);port.release(1)
        self.assertEqual([event for event in port.events if event[0]=='remove_attempt'],[('remove_attempt',1),('remove_attempt',2)])
        self.assertEqual(len(calls),2)

    def test_real_matrix_step_budget_and_jaws(self):
        env=NeedleRingsFullDof(max_episode_steps=1)
        try:
            tool=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
            orientations=[]
            for prefix,kin in zip(('psm','psm2'),env.kinematics):
                current=Rotation.from_quat(env.robot.link_pose(prefix+'_tool_yaw_link')[3:]).as_matrix()
                rcm=kin.forward({})['psm_remote_center_link'][:3,:3]
                orientations.append(rcm.T@current@tool)
            obs,reward,done,info=env.step_matrix([.005,0,0,.3],orientations[0],[-.005,0,0,.4],orientations[1])
            self.assertTrue(done);self.assertEqual(env.elapsed_steps,1)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(np.isfinite(env.robot.state.body_qd.numpy()).all())
            self.assertEqual(info['horizon_source'],'port rollout budget')
            for prefix,angle in [('psm',.3),('psm2',.4)]:
                self.assertAlmostEqual(float(env.robot.target[env.robot.coordinates[prefix+'_tool_gripper1_joint']]),-angle/2,places=6)
        finally:env.close()


if __name__=='__main__':unittest.main()

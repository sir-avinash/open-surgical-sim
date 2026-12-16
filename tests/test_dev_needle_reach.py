import unittest
import hashlib
import json
from pathlib import Path
import numpy as np
import newton
from scipy.spatial.transform import Rotation
from surgical_sim.envs.dev_needle_reach import DevNeedleReach


class DevReachCandidateTests(unittest.TestCase):


    def test_recorded_command_matches_fk_without_advancing_physics(self):
        env=DevNeedleReach(seed=0)
        try:
            self.assertEqual(env.ASSET_SOURCE,'dev')
            self.assertEqual(env.robot.arm_prefixes,['psm','ecm'])
            tray=env.tray_bodies['baseLink']
            joints=[j for j,child in enumerate(env.robot.builder.joint_child) if child==tray]
            self.assertEqual(len(joints),1)
            self.assertEqual(env.robot.builder.joint_type[joints[0]],newton.JointType.FREE)
            self.assertEqual(env.robot.builder.body_mass[tray],100.)
            self.assertEqual(env.RESET_SETTLE_STEPS,0)
            self.assertEqual(env._get_obs()['observation'].shape,(7,))
            before=env.robot.state.body_q.numpy().copy()
            action=np.array([.01,0,0,.7,.8]);saved=action.copy()
            result=env._set_action(action)
            self.assertTrue(result['success'])
            np.testing.assert_array_equal(action,saved)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertEqual(env.elapsed_steps,0)
            self.assertEqual(env.psm_1_jaw,[.8])
            self.assertEqual(env.robot.target[env.robot.coordinates['psm_tool_gripper1_joint']],0.)
            recorded=env.psm_1_matrices[0].copy();recorded[:3,3]*=env.SCALING
            tool=np.eye(4);tool[:3,:3]=[[0,-1,0],[0,0,1],[-1,0,0]]
            world=env.kinematics.forward({})['psm_remote_center_link']@recorded@np.linalg.inv(tool)
            values={name:env.robot.target[env.robot.coordinates[name]] for name in env.active}
            actual=env.kinematics.forward(values)['psm_tool_yaw_link']
            np.testing.assert_allclose(actual,world,atol=1e-5,rtol=0)
            target=env.robot.target.copy()
            for bad in ([0,0],[np.nan]*5):
                with self.assertRaises(ValueError):env._set_action(bad)
            np.testing.assert_array_equal(target,env.robot.target)
            self.assertEqual(len(env.psm_1_matrices),1)
        finally:env.close()

    def test_ecm_commands_are_separate_and_physical(self):
        env=DevNeedleReach(seed=1)
        try:
            indices=[i for name,i in env.robot.coordinates.items() if name.startswith('psm_')]
            targets=env.robot.target[indices].copy()
            before=env.robot.link_pose('ecm_end_link').copy()
            state=env.robot.state.body_q.numpy().copy()
            tray=env.tray_bodies['baseLink']
            env.command_ecm([.001,0,0])
            np.testing.assert_array_equal(env.robot.target[indices],targets)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),state)
            for _ in range(60):env.robot.step()
            self.assertGreater(np.linalg.norm(env.robot.link_pose('ecm_end_link')[:3]-before[:3]),1e-6)
            self.assertTrue(np.isfinite(env.robot.state.body_q.numpy()).all())
            self.assertGreater(env.robot.state.body_q.numpy()[tray,2]-state[tray,2],.01)
            first=env.reset(seed=1)
            self.assertEqual(env.RESET_SETTLE_STEPS,60)
            self.assertEqual(env.psm_1_matrices,[])
            second=env.reset(seed=1)
            for key in first:np.testing.assert_array_equal(first[key],second[key])
        finally:env.close()

    def test_ecm_reset_preserves_moving_scene_and_psm(self):
        env=DevNeedleReach(seed=0)
        try:
            env.command_ecm([.001,0,0])
            env._set_action([.1,0,0,0,0])
            for _ in range(12):env.robot.step()
            robot=env.robot
            q=robot.state.joint_q.numpy();qd=robot.state.joint_qd.numpy()
            target=robot.target.copy();bodies=robot.state.body_q.numpy()
            selected=[i for name,i in robot.coordinates.items() if name.startswith('ecm_')]
            velocities=[robot.builder.joint_qd_start[j] for name,j in robot.joints.items()
                        if name in robot.coordinates and name.startswith('ecm_')]
            other_q=np.setdiff1d(np.arange(len(q)),selected)
            other_d=np.setdiff1d(np.arange(len(qd)),velocities)
            self.assertGreater(np.linalg.norm(qd[other_d]),1e-5)
            env._reset_ecm_pos()
            for state in (robot.state,robot.next_state):
                np.testing.assert_array_equal(state.joint_q.numpy()[other_q],q[other_q])
                np.testing.assert_array_equal(state.joint_qd.numpy()[other_d],qd[other_d])
                np.testing.assert_array_equal(state.joint_qd.numpy()[velocities],0.)
            np.testing.assert_array_equal(robot.target[other_q],target[other_q])
            for name,value in zip(('ecm_yaw_joint','ecm_pitch_end_joint',
                                  'ecm_main_insertion_joint','ecm_tool_joint'),(0,.6,.2,0)):
                self.assertAlmostEqual(robot.measured_joints()[name],value,places=6)
            for body in (env.tray_bodies['baseLink'],robot.bodies['psm_tool_yaw_link']):
                np.testing.assert_allclose(robot.state.body_q.numpy()[body],bodies[body],atol=1e-6,rtol=0)
            saved=robot.state.joint_q.numpy().copy();saved_target=robot.target.copy()
            for prefix,values in [('bad',{}),('ecm',{'psm_yaw_joint':0}),
                                  ('ecm',{'ecm_yaw_joint':np.nan})]:
                with self.assertRaises(ValueError):robot.reset_arm_joints(prefix,values)
                np.testing.assert_array_equal(robot.state.joint_q.numpy(),saved)
                np.testing.assert_array_equal(robot.target,saved_target)
            robot.step()
            self.assertTrue(np.isfinite(robot.state.body_q.numpy()).all())
        finally:env.close()


if __name__=='__main__':unittest.main()

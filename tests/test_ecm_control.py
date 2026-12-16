import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import asset_path
from surgical_sim.envs.ecm import EcmEnv
from surgical_sim.envs.ecm_reach import ECMReach
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.robots.ecm_control import dh_kinematics,CameraVelocityController


class ECMControlTests(unittest.TestCase):

    def test_newton_action_integration(self):
        env=ECMReach(seed=0)
        q0=env.robot.measured_joints()
        q=np.array([q0[n] for n in env.active])
        action=np.array([.1,-.2,.3])
        rotation=Rotation.from_quat(env.robot.link_pose('ecm_tip_link')[3:]).as_matrix()
        expected=q+.05*env.camera_controller.velocity_to_joints(action*.01,q,rotation)
        result=env._camera_velocity_action(action)
        self.assertTrue(result['command_accepted'])
        np.testing.assert_allclose([env.robot.target[env.robot.coordinates[n]] for n in env.active],expected,atol=1e-7)
        for _ in range(24):env.robot.step()
        actual=env.robot.measured_joints()
        self.assertTrue(np.isfinite(list(actual.values())).all())
        self.assertGreater(np.linalg.norm(np.array([actual[n] for n in env.active])-q),1e-4)
        env.reset(seed=0)
        np.testing.assert_array_equal(env.camera_controller.homo_delta,np.zeros((2,1)))
        self.assertEqual(env.camera_controller.wz,0)
        env.close()


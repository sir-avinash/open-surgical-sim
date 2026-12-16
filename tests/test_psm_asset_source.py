import unittest
from unittest.mock import patch

import numpy as np

from surgical_sim.assets import asset_path
from surgical_sim.envs.needle_reach import NeedleReach


class DevAssetProbe(NeedleReach):
    # Deliberately only an asset-routing probe, not a registered Dev task.
    ASSET_SOURCE='dev'
    OBJECT_URDF='needle/needle_40mm_RL.urdf'


class AssetSourceTests(unittest.TestCase):
    def test_dev_routing_covers_kinematics_robot_and_scene(self):
        with patch('surgical_sim.envs.psm.asset_path',wraps=asset_path) as scene_paths, \
             patch('surgical_sim.backends.newton_robot.asset_path',wraps=asset_path) as robot_paths:
            env=DevAssetProbe(seed=0)
            try:
                self.assertTrue(scene_paths.call_args_list)
                self.assertTrue(robot_paths.call_args_list)
                for call in scene_paths.call_args_list+robot_paths.call_args_list:
                    self.assertEqual(call.args[1],'dev')
                names={call.args[0] for call in scene_paths.call_args_list}
                self.assertTrue({'psm/psm.urdf','table/table.urdf','tray/tray_pad.urdf','needle/needle_40mm_RL.urdf'} <= names)
                obs=env._get_obs()
                self.assertTrue(env.observation_space.contains(obs))
                target=env.robot.target.copy()
                env.step(np.zeros(5))
                self.assertTrue(np.isfinite(env.robot.state.body_q.numpy()).all())
                self.assertEqual(env.robot.target.shape,target.shape)
                # Reset must keep the chosen source rather than revert to main.
                scene_paths.reset_mock();robot_paths.reset_mock()
                env.reset(seed=0)
                for call in scene_paths.call_args_list+robot_paths.call_args_list:
                    self.assertEqual(call.args[1],'dev')
            finally:env.close()

    def test_unknown_source_fails_before_creating_robot(self):
        class Invalid(NeedleReach):ASSET_SOURCE='not-a-source'
        with patch('surgical_sim.envs.psm.NewtonRobot') as constructor:
            with self.assertRaises(ValueError):Invalid(seed=0)
            constructor.assert_not_called()
        self.assertEqual(NeedleReach.ASSET_SOURCE,'main')


if __name__=='__main__':unittest.main()

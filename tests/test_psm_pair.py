import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.robots.psm_pair import PsmPair


class PsmPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.pair=PsmPair()

    def test_both_imported_frames_match_independent_fk(self):
        p=self.pair;r=p.robot
        self.assertEqual(r.model.body_count,34)
        self.assertEqual(len(r.coordinates),24)
        for q in [[.1,.1,.5,.2,.1,-.1],[-.1,.15,.55,-.2,-.1,.1],[0,0,.5,0,0,0]]:
            commands={}
            for arm in range(2):commands.update(p._rename(dict(zip(p.active,q)),arm))
            r.reset_joint(commands)
            for arm,prefix in enumerate(p.prefixes):
                expected=p.kinematics[arm].forward(dict(zip(p.active,q)))['psm_tool_yaw_link']
                actual=r.link_pose(prefix+'_tool_yaw_link')
                np.testing.assert_allclose(actual[:3],expected[:3,3],atol=2e-6)
                np.testing.assert_allclose(Rotation.from_quat(actual[3:]).as_matrix(),expected[:3,:3],atol=1e-6)

    def test_independent_targets_and_physical_motion(self):
        p=PsmPair();r=p.robot
        before=r.state.body_q.numpy().copy();target=r.target.copy()
        joint='psm2_main_insertion_joint';index=r.coordinates[joint]
        r.command({joint:target[index]+.02})
        np.testing.assert_array_equal(r.state.body_q.numpy(),before)
        primary=[i for name,i in r.coordinates.items() if name.startswith('psm_')]
        np.testing.assert_array_equal(r.target[primary],target[primary])
        for _ in range(48):r.step()
        self.assertGreater(r.measured_joints()[joint]-target[index],.015)
        np.testing.assert_allclose(r.link_pose('psm_tool_yaw_link')[:3],before[r.bodies['psm_tool_yaw_link'],:3],atol=5e-4)
        self.assertEqual(p.observation().shape,(14,))
        self.assertTrue(np.isfinite(p.observation()).all())

    def test_failed_second_ik_does_not_command_first(self):
        p=PsmPair();before=p.robot.target.copy()
        with patch.object(p.kinematics[1],'inverse',return_value={'success':False}):
            with self.assertRaises(RuntimeError):p.apply_action([.1,0,0,0,-.5,0,0,0,0,-.5])
        np.testing.assert_array_equal(p.robot.target,before)
        for action in [np.zeros(9),np.full(10,np.nan)]:
            with self.assertRaises(ValueError):p.apply_action(action)

    def test_cross_arm_collision_masks_remain_enabled(self):
        m=self.pair.robot.solver.mj_model
        geoms=[]
        for prefix in self.pair.prefixes:
            body=m.body(f'{prefix}_{prefix}_tool_gripper1_link').id
            geoms.append(int(np.flatnonzero(m.geom_bodyid==body)[0]))
        a,b=geoms
        self.assertTrue((m.geom_contype[a]&m.geom_conaffinity[b]) or (m.geom_contype[b]&m.geom_conaffinity[a]))

from unittest.mock import patch
import unittest
from types import SimpleNamespace
import numpy as np
import newton
from scipy.spatial.transform import Rotation
from surgical_sim.envs.peg_board import PegBoard


class PegBoardRuntimeTests(unittest.TestCase):
    def test_positive_reported_rows_retain_both_jaws(self):
        from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
        motor=WarpCoupledContactMotor.__new__(WarpCoupledContactMotor)
        motor.body_map=np.arange(3)
        motor.model=SimpleNamespace(geom_bodyid=np.array([0,1,2]))
        motor.data=SimpleNamespace(contact=[
            SimpleNamespace(geom=(0,2),dist=-.003),
            SimpleNamespace(geom=(1,2),dist=.00004013)])
        env=PegBoard.__new__(PegBoard);env.robot=SimpleNamespace(motor_controller=motor)
        self.assertEqual(motor.touching_bodies([0,1],[2]),[True,False])
        self.assertEqual(env._touching_bodies([0,1],[2]),[True,True])
        self.assertEqual(env._touching_bodies([0,1],[99]),[False,False])

    def test_interface_and_attachment_frame(self):
        env = PegBoard(seed=0)
        try:
            obs = env._get_obs()
            marker = env.source_bodies[3]['baseLink']
            np.testing.assert_allclose(env.robot.state.body_q.numpy()[marker,:3], env.goal, atol=2e-7, rtol=0)
            marker_shapes = [i for i,b in enumerate(env.robot.builder.shape_body) if b == marker]
            self.assertTrue(marker_shapes)
            self.assertTrue(all(not env.robot.builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES for i in marker_shapes))
            self.assertEqual(obs['observation'].shape, (35,))
            self.assertEqual(obs['achieved_goal'].shape, (3,))
            self.assertEqual(obs['desired_goal'].shape, (3,))
            self.assertEqual(len(env._waypoints), 12)
            self.assertEqual(len(env.subgoals), 3)
            self.assertEqual(env.compute_reward(env.goal, env.goal), 0.)
            self.assertEqual(env.compute_reward(env.goal + [1, 0, 0], env.goal), -1.)
            action, index = env.get_oracle_action(obs)
            self.assertEqual(action.shape, (10,))
            self.assertEqual(index, 0)
            before = env.robot.state.body_q.numpy().copy()
            # The source may build the parent anchor from ring 9 while its
            # child is selected ring 8. Verify the real weld gets that frame.
            weld = env._attach(1, 9, 8, 30.)
            self.assertEqual(weld.max_force, 30.)
            self.assertEqual(weld.child, env.source_bodies[8]['baseLink'])
            native = int(np.flatnonzero(env.robot.solver.mjc_body_to_newton.numpy()[0] == env.source_bodies[9]['baseLink'])[0])
            parent_rotation = Rotation.from_matrix(weld.data.xmat[weld.native_parent].reshape(3, 3))
            np.testing.assert_allclose(weld.data.xipos[weld.native_parent] + parent_rotation.apply(weld.offset), weld.data.xipos[native], atol=1e-12)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(), before)
            weld.release()
            self.assertNotIn(weld, env.robot.force_controllers)
            # The source's finite-iteration IK submits finite candidates even
            # when their residual and target limits fail the old bounded gate.
            before = env.robot.state.body_q.numpy().copy()
            candidates = []
            for arm in (0, 1):
                measured = env.robot.measured_joints()
                values = {n: measured[n.replace('psm_', 'psm2_', 1) if arm else n] for n in env.ACTIVE}
                values['psm_tool_pitch_joint'] = 2.159
                candidates.append({'positions': values, 'position_error': .0052, 'rotation_error': .0017})
            with patch('surgical_sim.robots.source_ik.psm_source_ik', side_effect=candidates):
                env.command_action(np.zeros(10))
            for prefix in ('psm', 'psm2'):
                index = env.robot.coordinates[prefix + '_tool_pitch_joint']
                self.assertAlmostEqual(float(env.robot.target[index]), 2.159, places=6)
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(), before)
            with patch.object(env.robot, 'step') as physics:
                # Horizon check does not need another full physical rollout.
                env.elapsed_steps = 99
                _, reward, done, info = env.step(np.zeros(10))
                self.assertEqual(physics.call_count, 48)
                self.assertTrue(done)
                self.assertIn('is_success', info)
                for invalid in (np.zeros(9), np.full(10, np.nan), np.zeros((10, 1))):
                    with self.assertRaises(ValueError):
                        env.step(invalid)
                self.assertEqual(physics.call_count, 48)
            initial = env.reset(seed=0)
            np.testing.assert_array_equal(initial['observation'], obs['observation'])
            self.assertEqual(env.elapsed_steps, 0)
            self.assertEqual(env.attachment.live, {})
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()

import unittest
import numpy as np
from surgical_sim.envs.needle_reach import NeedleReach

class NeedleReachTests(unittest.TestCase):
    def test_seeded_reset_native_contact_and_oracle(self):
        env=NeedleReach(seed=0)
        initial=env._get_obs()
        model,data=env.robot.solver.mj_model,env.robot.solver.mj_data
        # This is a settled rigid needle on the actual tray, not a hidden latch.
        needle=env.robot.state.body_q.numpy()[env.needle_bodies['baseLink'],:3]
        self.assertGreater(needle[2],3.40)
        self.assertLess(needle[2],3.43)
        self.assertGreater(data.ncon,0)
        self.assertTrue(env.observation_space.contains(initial))
        obs=env.reset(seed=0)
        for key in obs:np.testing.assert_allclose(obs[key],initial[key],atol=1e-7)
        for i in range(50):
            obs,reward,done,info=env.step(env.get_oracle_action(obs))
            if info['is_success']:break
        self.assertTrue(info['is_success'])
        self.assertEqual(reward,0.)
        self.assertFalse(done) # success alone does not terminate original SurRoL
        self.assertLess(np.linalg.norm(obs['achieved_goal']-obs['desired_goal'])/5,.005)
        env.elapsed_steps=49
        _,_,done,info=env.step(np.zeros(5))
        self.assertTrue(done);self.assertTrue(info['TimeLimit.truncated'])
        env.close()

    def test_invalid_command_does_not_partially_modify_target(self):
        env=NeedleReach(seed=2);saved=env.robot.target.copy()
        with self.assertRaises(ValueError):env.robot.command({'psm_yaw_joint':.1,'psm_main_insertion_joint':99})
        np.testing.assert_array_equal(env.robot.target,saved)
        env.close()

    def test_reset_coordinates_survive_first_physics_tick(self):
        env=NeedleReach(seed=0)
        robot=env.robot
        self.assertEqual(len(robot.builder.constraint_mimic_joint0),5)
        pose={'psm_yaw_joint':.18,'psm_pitch_end_joint':-.01,
              'psm_main_insertion_joint':.7,'psm_tool_roll_joint':-.34,
              'psm_tool_pitch_joint':-.05,'psm_tool_yaw_joint':-.17}
        robot.reset_joint(pose)
        for state in (robot.state,robot.next_state):
            np.testing.assert_array_equal(state.joint_q.numpy(),robot.target)
            np.testing.assert_array_equal(state.joint_qd.numpy(),0.)
        before=robot.link_pose('psm_tool_yaw_link')[:3]
        robot.step()
        self.assertLess(np.linalg.norm(robot.link_pose('psm_tool_yaw_link')[:3]-before),.001)
        for name,value in pose.items():self.assertAlmostEqual(robot.measured_joints()[name],value,delta=.001)
        env.close()

    def test_gymnasium_interface(self):
        from surgical_sim.envs.gymnasium_adapter import SurrolEnv
        from gymnasium.utils.env_checker import check_env
        env=SurrolEnv(seed=1)
        check_env(env,skip_render_check=True)
        env.close()

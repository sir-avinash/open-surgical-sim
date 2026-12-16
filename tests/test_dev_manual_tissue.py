import unittest
import hashlib
import json
import numpy as np
import newton
from surgical_sim.assets import ROOT, asset_path
from surgical_sim.envs.dev_manual_tissue import DevManualTissue
from surgical_sim.input.dev_tissue import tissue_input


class ManualTissueTests(unittest.TestCase):

    def test_scene_frames_and_independent_resets(self):
        env=DevManualTissue(seed=0,particles=128)
        try:
            np.testing.assert_array_equal(env.workspace_limits1,env.layout.workspace)
            np.testing.assert_allclose(env.robot.state.body_q.numpy()[env.needle_bodies['baseLink']], [0,0,0,0,0,0,1],atol=1e-8)
            self.assertEqual(env.tissue.mu,10000/(2*1.2))
            self.assertTrue(env.ecm_bodies)
            b=env.robot.builder
            for name,value in {'ecm_pitch_end_joint':.6,'ecm_main_insertion_joint':.2,'ecm_pitch_bottom_joint':-.6}.items():
                j=b.joint_label.index('ecm/'+name)
                self.assertAlmostEqual(float(env.robot.state.joint_q.numpy()[b.joint_q_start[j]]),value,places=6)
            self.assertFalse(any('tray' in n for n in env.robot.model.body_label))
            initial_particles=env.tissue.positions().copy()
            env.frame(tissue_input(triggered=('r',),down=('q','c')))
            self.assertEqual(env.loop.frames,1);self.assertEqual(env.elapsed_steps,0)
            self.assertEqual(env.threshold,.03)
            self.assertTrue(np.isfinite(env.tissue.positions()).all())
            body=env.needle_bodies['baseLink']
            poses=env.robot.state.body_q.numpy().copy()
            env.reset_tissue()
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),poses)
            self.assertFalse(np.array_equal(env.tissue.positions(),initial_particles))
            particles=env.tissue.positions().copy()
            q=env.robot.state.joint_q.numpy().copy()
            env.reset_needle()
            np.testing.assert_array_equal(env.tissue.positions(),particles)
            np.testing.assert_allclose(env.robot.state.body_q.numpy()[body,:3],env.layout.needle_saved_position,atol=2e-7)
            np.testing.assert_allclose(env.robot.state.body_q.numpy()[body,3:],[0,0,0,1],atol=1e-8)
            for index in env.robot.coordinates.values():self.assertEqual(env.robot.state.joint_q.numpy()[index],q[index])
            self.assertIsNone(env._contact_constraint)
            self.assertEqual(env.robot.force_controllers,[])
            old_model=env.robot.model
            env.reset(seed=0)
            self.assertIsNot(old_model,env.robot.model)
            self.assertIs(env.coupling.model,env.robot.model)
            np.testing.assert_array_equal(env.tissue.positions(),initial_particles)
            with self.assertRaises(NotImplementedError):env.step(np.zeros(5))
        finally:env.close()


if __name__=='__main__':unittest.main()

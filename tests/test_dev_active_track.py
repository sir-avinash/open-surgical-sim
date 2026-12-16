"""Original Dev trajectory/scene/timing contracts; images remain unverified."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scipy import interpolate
from scipy.spatial.transform import Rotation
from surgical_sim.envs.dev_ecm_active_track import DevActiveTrack
from surgical_sim.tasks.dev_tracking_trajectory import DevTrackingTrajectory


class DevActiveTrackTests(unittest.TestCase):


    def test_callback_timing_force_caps_horizon_and_wrap(self):
        env=DevActiveTrack.__new__(DevActiveTrack)
        ticks=[];targets=[];actions=[]
        env.robot=SimpleNamespace(step=lambda **kwargs:ticks.append(kwargs))
        env.target_constraint=SimpleNamespace(set_target=lambda p,**kw:targets.append((p,kw)))
        env.trajectory=DevTrackingTrajectory(np.array(env.WORKSPACE_LIMITS),seed=17)
        env.trajectory.set_step(1748);env._trajectory_index=1748
        env.elapsed_steps=499;env.goal=np.zeros(2)
        env._apply_action=lambda a:actions.append(a.copy()) or {}
        obs=np.r_[np.zeros(7),.2,-.3,.4];env._get_obs=lambda:obs
        result,reward,done,info=env.step([2,-2,.5])
        self.assertIs(result,obs);self.assertTrue(done);self.assertTrue(info['TimeLimit.truncated'])
        self.assertEqual(len(ticks),34);self.assertTrue(all(t=={'substeps':1} for t in ticks))
        self.assertEqual(len(targets),10);self.assertTrue(all(t[1]=={'max_force':50.} for t in targets))
        self.assertEqual(env._trajectory_index,8)
        np.testing.assert_array_equal(actions[0],[1,-1,.5])
        self.assertAlmostEqual(reward,1.-np.linalg.norm(obs[7:9])/2-abs(obs[-1])*.1)


    def test_optional_mask_extension_lifecycle(self):
        from pxr import Usd,UsdGeom
        from tests.tracking_helpers import SyntheticMaskCamera
        stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,'Z')
        env=DevActiveTrack(seed=0,trajectory_seed=17,stage=stage,
            observation_mode='isaac',camera_factory=SyntheticMaskCamera)
        try:
            before=env.robot.state.body_q.numpy().copy();obs=env._get_obs()
            self.assertEqual(obs.shape,(10,));self.assertEqual(obs[6],1.)
            np.testing.assert_array_equal(obs[7:9],[15.5/128,-.5/128])
            np.testing.assert_array_equal(env.robot.state.body_q.numpy(),before)
            self.assertEqual(set(env.camera.objects.values()),set(range(21)))
            self.assertFalse(env.bridge.unhandled_textures)
            old=env.camera;env.reset(seed=0);self.assertTrue(old.closed)
        finally:env.close()
        self.assertFalse(stage.GetPrimAtPath('/DevActiveTrack'))


if __name__=='__main__':unittest.main()

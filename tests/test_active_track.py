import unittest
from types import SimpleNamespace
import numpy as np
from surgical_sim.envs.ecm_active_track import ActiveTrack
from surgical_sim.tasks.tracking_trajectory import TrackingTrajectory
from surgical_sim.tasks.contracts import active_track_reward


class ActiveTrackTests(unittest.TestCase):
    def test_action_timing_force_caps_and_horizon(self):
        env=ActiveTrack.__new__(ActiveTrack)
        ticks=[];targets=[];actions=[]
        env.robot=SimpleNamespace(step=lambda **kwargs:ticks.append(kwargs))
        env.target_constraint=SimpleNamespace(set_target=lambda p,**kw:targets.append((p,kw)))
        env.trajectory=TrackingTrajectory(np.array(env.WORKSPACE_LIMITS),seed=0)
        env.trajectory.set_step(1);env._trajectory_index=0
        env.elapsed_steps=499;env.goal=np.zeros(2)
        env._apply_action=lambda a:actions.append(a.copy()) or {}
        obs=np.r_[np.zeros(7),.2,-.3,.4]
        env._get_obs=lambda:obs
        result,reward,done,info=env.step([2,-2,.5])
        self.assertIs(result,obs);self.assertTrue(done)
        self.assertTrue(info['TimeLimit.truncated']);self.assertFalse(info['target_lost'])
        self.assertEqual(len(ticks),34)
        self.assertTrue(all(t=={'substeps':1} for t in ticks))
        self.assertEqual(len(targets),10)
        self.assertTrue(all(t[1]=={'max_force':50.} for t in targets))
        self.assertEqual(env._trajectory_index,11)
        np.testing.assert_array_equal(actions[0],[1,-1,.5])
        self.assertEqual(reward,active_track_reward(obs,np.zeros(2)))

    def test_source_loss_boundaries(self):
        for x,y,lost in [(-1.2,0,True),(-1.199,0,False),(1.1,0,True),(0,-1.1,True),(0,1.1,True),(0,1.099,False)]:
            env=ActiveTrack.__new__(ActiveTrack)
            env.elapsed_steps=0;env.goal=np.zeros(2)
            env.robot=SimpleNamespace(step=lambda **kw:None)
            env.target_constraint=SimpleNamespace(set_target=lambda *a,**kw:None)
            env.trajectory=SimpleNamespace(step=lambda:[0,0],get_step=lambda:10)
            env._apply_action=lambda a:{}
            env._get_obs=lambda:np.r_[np.zeros(7),x,y,0]
            _,_,done,info=env.step([0,0,0])
            self.assertEqual(done,lost);self.assertEqual(info['target_lost'],lost)
            self.assertFalse(info['TimeLimit.truncated'])

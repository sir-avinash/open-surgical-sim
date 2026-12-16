from types import SimpleNamespace
import unittest
import numpy as np
from surgical_sim.learning.samplers import Sampler


class Environment:
    def __init__(self,early=False):
        self.early=early
        self.action_space=SimpleNamespace(sample=lambda:np.array([.25]))
    def observation(self):
        return {'observation':np.array([self.time]),'achieved_goal':np.array([self.time]),'desired_goal':np.array([3])}
    def reset(self):self.time=0;return self.observation()
    def step(self,action):
        self.time+=1
        return self.observation(),float(self.time),self.early or self.time==3,{'is_success':self.time==3}
    def render(self,mode):
        assert mode=='rgb_array'
        return np.full((2,2,3),self.time,dtype=np.uint8)


class SamplerTests(unittest.TestCase):
    def test_legacy_render_timing_noise_and_random_branch(self):
        calls=[]
        agent=SimpleNamespace(get_action=lambda obs,noise:(calls.append(noise) or np.array([.5])))
        sampler=Sampler(Environment(),agent,3)
        status,batch,steps=sampler.sample_episode(is_train=True,render=True)
        self.assertEqual(steps,3);self.assertEqual(calls,[True]*3)
        np.testing.assert_array_equal([image[0,0,0] for image in status.image],[0,1,2])
        np.testing.assert_array_equal(batch.obs[0,:,0],[0,1,2,3])
        np.testing.assert_array_equal(batch.actions[0,:,0],[.5]*3)
        np.testing.assert_array_equal(batch.dones[0,:,0],[False,False,True])
        # Source intersects row keys: final-only 'done' is absent from status.
        self.assertNotIn('done',status)
        _,random_batch,_=sampler.sample_episode(is_train=False,random_act=True)
        self.assertEqual(calls,[True]*3)
        np.testing.assert_array_equal(random_batch.actions[0,:,0],[.25]*3)

    def test_source_fixed_horizon_rejects_early_termination(self):
        agent=SimpleNamespace(get_action=lambda obs,noise:np.zeros(1))
        with self.assertRaises(AssertionError):Sampler(Environment(early=True),agent,3).sample_episode(False)


if __name__=='__main__':unittest.main()

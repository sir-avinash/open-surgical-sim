"""Shared helpers imported by other tests."""
import ast
import copy
import hashlib
import json
import math
import os
import tempfile
import unittest
from abc import abstractmethod
from pathlib import Path
from types import SimpleNamespace
import numpy as np

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest('Learning requires the optional Torch runtime; use SIM_MODULE=unittest bash scripts/run_surrol.sh') from exc

from surgical_sim.assets import ROOT
from surgical_sim.learning import make_agent,make_replay,agent_config,AGENTS
from surgical_sim.learning.episodes import (validate_episodes,save_episodes,load_episodes,
    from_source_demonstrations,to_source_demonstrations,collect_episode)
from surgical_sim.learning.checkpoint import save_checkpoint,load_checkpoint
from surgical_sim.learning.replay_buffer import HERSampler,HERSamplerSeq,HerReplayBuffer
from surgical_sim.learning.normalizer import Normalizer
from surgical_sim.learning.utils import AttrDict
from surgical_sim.learning.training import TrainingSession

torch.set_num_threads(1)
LEARNING_DEVICE=os.environ.get("SURGICAL_LEARNING_TEST_DEVICE","cpu")




def toy_env():
    from gymnasium import spaces
    def reward(achieved,desired,info=None):
        return -(np.linalg.norm(np.asarray(achieved)-desired,axis=-1)>.05).astype(float)
    return SimpleNamespace(max_episode_steps=6,compute_reward=reward,
        observation_space=spaces.Dict({k:spaces.Box(-np.inf,np.inf,shape=(size,),dtype=np.float64)
            for k,size in [('observation',7),('achieved_goal',3),('desired_goal',3)]}),
        action_space=spaces.Box(-1.,1.,shape=(5,),dtype=np.float32))


def episodes():
    rng=np.random.RandomState(71)
    return validate_episodes(dict(obs=rng.uniform(-.2,.2,(3,7,7)),ag=rng.uniform(-.2,.2,(3,7,3)),
        g=rng.uniform(-.2,.2,(3,6,3)),actions=rng.uniform(-.8,.8,(3,6,5)),
        dones=np.tile([0,0,0,0,0,1],(3,1))[:,:,None]))


def overrides(name):
    values={'hidden_dim':32,'update_epoch':1}
    if name in ('CoL','AWAC'):values['offline_steps']=2
    if name=='AMP':values['update_disc_epoch']=1
    if name=='AWAC':values['n_action_samples']=3
    return values





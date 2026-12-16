"""Adapted from SurRoL Dev cb797f3 (MIT, Copyright 2021 Med-AIR@CUHK).

The learning equations and source quirks are retained. See provenance.json
and LICENSE for source files and the scope of platform adaptations.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..normalizer import Normalizer
from ..critics import Critic
from ..policies import DeterministicActor
from ..utils import AttrDict
from .ddpgbc import DDPGBC


class BC(DDPGBC):
    def update_actor(self, obs, action):
        metrics = dict()

        action_out = self.actor(obs)
        bc_loss = -self.norm_dist(action_out, action).mean()

        # Optimize actor loss
        self.actor_optimizer.zero_grad()
        bc_loss.backward()
        self.actor_optimizer.step()

        metrics['bc_loss'] = bc_loss.item()
        return metrics

    def update(self, replay_buffer, demo_buffer):
        metrics = dict()

        for i in range(self.update_epoch):
            # sample from replay buffer
            obs, action, reward, done, next_obs = self.get_samples(demo_buffer)

            # update critic and actor
            metrics.update(self.update_actor(obs, action))

        return metrics

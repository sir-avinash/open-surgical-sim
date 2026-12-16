"""Explicit AWAC endpoint-density adaptation; pinned AWAC remains unchanged."""
import math
import torch
from .agents.awac import AWAC
from .utils import AttrDict


class InteriorLikelihoodAWAC(AWAC):
    """Evaluate only action likelihood inside tanh support; retain original Q inputs."""
    def __init__(self, env_params, sampler, agent_cfg):
        epsilon = float(agent_cfg.awac_log_prob_epsilon)
        if not math.isfinite(epsilon) or not torch.finfo(torch.float32).eps <= epsilon < 1:
            raise ValueError('AWAC likelihood epsilon must be finite and in [float32 epsilon, 1)')
        self.likelihood_epsilon = epsilon
        super().__init__(env_params, sampler, agent_cfg)

    def update_actor(self, obs, action):
        if not torch.isfinite(action).all() or (action.abs() > 1).any():
            raise ValueError('AWAC likelihood adaptation requires finite actions in [-1, 1]')
        dist = self.actor(obs)
        likelihood_action = action.clamp(-1+self.likelihood_epsilon, 1-self.likelihood_epsilon)
        log_prob = dist.log_prob(likelihood_action).sum(-1, keepdim=True).clamp(-30, 30)
        weights = self._compute_weights(obs, action)
        actor_loss = -(log_prob * weights).sum() + action.pow(2).mean()
        if not torch.isfinite(actor_loss):
            raise FloatingPointError('Nonfinite adapted AWAC actor loss')
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        return AttrDict(actor_loss=actor_loss.item(), log_prob=log_prob.mean().item())

"""Experimental Dev NeedleRegraspRL with its 200 g source needle."""
from .needle_regrasp_bimanual import NeedleRegrasp
from .dev_psm_rl import DevPsmRLMixin
from surgical_sim.robots.dev_psm_pair import DevRLPsmPair
from surgical_sim.backends.source_needle import source_needle_motor
from surgical_sim.robots.rotations import bullet_euler


class DevNeedleRegrasp(NeedleRegrasp):
    ASSET_SOURCE='dev'
    NEEDLE_URDF='needle/needle_40mm_RL_regrasp.urdf'
    _add_ground=DevPsmRLMixin._add_ground

    def __init__(self,seed=None,max_init_attempts=20,controller_factory=source_needle_motor):
        self.robot=None
        super().__init__(seed=seed,max_init_attempts=max_init_attempts,controller_factory=controller_factory)

    def _make_pair(self):
        pair=DevRLPsmPair(scale=self.SCALING,mode='pitch',scene_builder=self._scene,
            workspace_limits=[[[.55,.6],[.01,.08],[.695,.745]],[[.55,.6],[-.08,-.01],[.695,.745]]],
            controller_factory=self.controller_factory)
        for name in ('psm_1_matrices','psm_2_matrices','psm_1_jaw','psm_2_jaw'):setattr(self,name,getattr(pair,name))
        return pair

    def reset(self,seed=None):
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def _get_obs(self):
        obs=super()._get_obs();poses=self.robot.state.body_q.numpy()
        for index,name in enumerate(self.WAYPOINT_NAMES):
            obs['observation'][26+6*index:29+6*index]=bullet_euler(poses[self.needle_bodies[name],3:])
        return obs

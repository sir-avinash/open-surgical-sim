"""Explicit Gymnasium adaptation; legacy SurRoL four-value API stays available."""
import gymnasium as gym
from . import make

class SurrolEnv(gym.Env):
    metadata={'render_modes':['rgb_array']}
    def __init__(self,task_id='NeedleReach-v0',render_mode=None,render_stage=None,render_layout='camera',**kwargs):
        if render_mode not in (None,'rgb_array'):raise ValueError('Expected render_mode=None or rgb_array')
        if render_layout not in ('camera','source'):raise ValueError('Expected camera or source render layout')
        from surgical_sim.tasks.timing import action_frame_rate
        self.metadata={**type(self).metadata,"render_fps":float(action_frame_rate(task_id))}
        self.render_layout=render_layout
        self.render_mode=render_mode;self.render_stage=render_stage;self._view=None
        self.legacy=make(task_id,**kwargs)
        if render_mode is not None:
            from surgical_sim.rendering.factory import view_entry
            try:
                view_entry(self.legacy)
                if render_layout=='source':
                    from surgical_sim.rendering.source_ecm import validate_source_layout
                    validate_source_layout(self.legacy)
            except Exception:
                self.legacy.close()
                raise
        self.action_space=self.legacy.action_space
        self.observation_space=self.legacy.observation_space
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        return self.legacy.reset(seed=seed),{}
    def step(self,action):
        obs,reward,done,info=self.legacy.step(action)
        truncated=bool(info.get('TimeLimit.truncated',False))
        terminated=bool(info.get('target_lost',done and not truncated))
        return obs,float(reward),terminated,truncated,info
    def compute_reward(self,achieved_goal,desired_goal,info=None):
        return self.legacy.compute_reward(achieved_goal,desired_goal,info)
    def render(self):
        if self.render_mode is None:return None
        if self._view is None:
            from surgical_sim.rendering.factory import create_view
            if self.render_layout=='source':
                from surgical_sim.rendering.source_ecm import SourceECMView
                self._view=SourceECMView(self.legacy,self.render_stage)
            else:self._view=create_view(self.legacy,self.render_stage)
        return self._view.capture()['rgb']

    def close(self):
        if self._view is not None:
            self._view.close();self._view=None
        self.legacy.close()

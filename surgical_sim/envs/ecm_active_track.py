"""Experimental rendered ActiveTrack; source force-driven trajectory and timing."""
import numpy as np
from .ecm_static_track import StaticTrack
from surgical_sim.tasks.tracking_trajectory import TrackingTrajectory
from surgical_sim.tasks.active_track_scene import sample_active_cubes
from surgical_sim.tasks.ecm_tracking import tracking_oracle
from surgical_sim.tasks.contracts import active_track_reward
from surgical_sim.backends.world_target import WorldTarget


def source_motor_240hz(robot):
    from surgical_sim.backends.source_motor import SourceResponseMotor
    import mujoco
    robot.solver.mj_model.opt.integrator=mujoco.mjtIntegrator.mjINT_EULER
    motor=SourceResponseMotor(robot)
    motor.physics_substeps=1


class ActiveTrack(StaticTrack):
    SCENE_PATH='/ActiveTrack'
    CAMERA_PATH='/ActiveTrackCamera'
    CUBE_SCALE=.8
    WORKSPACE_LIMITS=((-0.3,.6),(-.4,.4),(.05,.05))
    max_episode_steps=500

    def __init__(self, seed=None, trajectory_seed=None, stage=None, controller_factory=source_motor_240hz):
        # Upstream seed=None gives a new entropy-seeded path at each reset.
        # An explicit trajectory seed is provided for reproducible comparisons.
        self.trajectory_seed=trajectory_seed
        self._trajectory_index=0
        super().__init__(seed=seed,stage=stage,controller_factory=controller_factory)
        from gymnasium import spaces
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(10,),dtype=np.float64)

    def _cube_samples(self):
        self.trajectory=TrackingTrajectory(self.workspace_limits,seed=self.trajectory_seed,rng=self.rng)
        self.trajectory.set_step(self._trajectory_index)
        return sample_active_cubes(self.rng,self.trajectory.step())

    def _setup_robot(self):
        self.robot.reset_joint(dict(zip(self.active,[0,0,.02,0])))
        self.target_constraint=WorldTarget(self.robot,self.robot.bodies['ecm_base_link'],self.cube_bodies[0],
            self.cube_samples[0]['position'],max_force=500.)

    def _sample_goal(self):return np.zeros(2)
    def _get_obs(self):return super()._get_obs()['observation']
    def compute_reward(self, achieved, desired, info=None):return active_track_reward(achieved,desired)
    def get_oracle_action(self, obs):return tracking_oracle(obs[-3:-1],self.camera_controller,mode='active')

    def step(self, action):
        action=np.asarray(action,float)
        if action.shape==(3,1):action=action[:,0]
        if action.shape!=(3,) or not np.isfinite(action).all():raise ValueError('Expected finite action (3,)')
        info=self._apply_action(np.clip(action,-1,1))
        for _ in range(24):self.robot.step(substeps=1)
        # Source callback runs ten additional 240-Hz physics ticks AFTER the
        # ordinary 0.1-second action. Only the constraint target is changed.
        for _ in range(10):
            xy=self.trajectory.step();self._trajectory_index=self.trajectory.get_step()
            self.target_constraint.set_target(np.r_[xy,.05],max_force=50.)
            self.robot.step(substeps=1)
        self.elapsed_steps+=1
        obs=self._get_obs();centroid=obs[-3:-1]
        truncated=self.elapsed_steps>=self.max_episode_steps
        lost=not (-1.2<centroid[0]<1.1 and -1.1<centroid[1]<1.1)
        info.update({'achieved_goal':centroid.copy(),'TimeLimit.truncated':truncated,'target_lost':lost,'backend':'newton'})
        return obs,self.compute_reward(obs,self.goal),bool(lost or truncated),info

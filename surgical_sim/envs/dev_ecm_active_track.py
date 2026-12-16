"""Experimental Dev ActiveTrack with the original zero-image projection path."""
import numpy as np
from .dev_ecm_static_track import DevStaticTrack
from .ecm_active_track import ActiveTrack
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.backends.world_target import WorldTarget
from surgical_sim.tasks.dev_tracking_trajectory import DevTrackingTrajectory
from surgical_sim.tasks.active_track_scene import sample_active_cubes


def source_active_motor(robot):
    # Bullet advances explicit constraint velocities once per 240-Hz tick.
    # implicitfast changes the transient angular response of the world weld.
    import mujoco
    robot.solver.mj_model.opt.integrator=mujoco.mjtIntegrator.mjINT_EULER
    return CoupledContactMotor(robot)


class DevActiveTrack(DevStaticTrack):
    SCENE_PATH='/DevActiveTrack'
    CAMERA_PATH='/DevActiveTrackCamera'
    CUBE_SCALE=.8
    WORKSPACE_LIMITS=((-0.3,.6),(-.4,.4),(.05,.05))
    GOAL_SIZE=2
    max_episode_steps=500
    step=ActiveTrack.step
    compute_reward=ActiveTrack.compute_reward
    get_oracle_action=ActiveTrack.get_oracle_action
    _sample_goal=ActiveTrack._sample_goal

    def __init__(self,seed=None,trajectory_seed=None,stage=None,controller_factory=source_active_motor,
                 camera_factory=None,observation_mode='source_stub'):
        self.trajectory_seed=trajectory_seed
        self._trajectory_index=0
        super().__init__(seed=seed,stage=stage,controller_factory=controller_factory,
                         camera_factory=camera_factory,observation_mode=observation_mode)
        from gymnasium import spaces
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(10,),dtype=np.float64)

    def _cube_samples(self):
        self.trajectory=DevTrackingTrajectory(self.workspace_limits,seed=self.trajectory_seed,rng=self.rng)
        self.trajectory.set_step(self._trajectory_index)
        return sample_active_cubes(self.rng,self.trajectory.step())

    def _setup_robot(self):
        super()._setup_robot()
        self.target_constraint=WorldTarget(self.robot,self.robot.bodies['ecm_base_link'],self.cube_bodies[0],
            self.cube_samples[0]['position'],max_force=500.)

    def _get_obs(self):return super()._get_obs()['observation']

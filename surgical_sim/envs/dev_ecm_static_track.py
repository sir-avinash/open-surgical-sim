"""Dev StaticTrack preserving the published zero-image observation path.

The opt-in ``isaac`` observation mode replaces the upstream renderer stub with
real segmentation. It is an extension, not source-equivalent observation logic.
"""
import numpy as np
from .ecm_static_track import StaticTrack
from .ecm import EcmEnv
from .dev_ecm_reach import DevECMReach
from .dev_ecm_misorient import DevMisOrient
from .dev_psm_rl import DevPsmRLMixin
from .psm import PsmEnv
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.robots.ecm_camera import centroid_projection


class DevStaticTrack(StaticTrack):
    ASSET_SOURCE='dev'
    SCENE_PATH='/DevStaticTrack'
    CAMERA_PATH='/DevStaticTrackCamera'
    DISTANCE_THRESHOLD=.02
    MISORIENTATION_THRESHOLD=.01
    QPOS_ECM=(0.,.6,.04,0.)
    ACTION_ECM_SIZE=3
    _add_asset=PsmEnv._add_asset
    _add_ground=DevPsmRLMixin._add_ground
    _set_action_ecm=DevMisOrient._set_action_ecm
    command_ecm=DevMisOrient._set_action_ecm
    _reset_ecm_pos=DevECMReach._reset_ecm_pos

    def __init__(self,seed=None,stage=None,controller_factory=CoupledContactMotor,camera_factory=None,
                 observation_mode='source_stub'):
        if observation_mode not in ('source_stub','isaac'):raise ValueError('Expected source_stub or isaac observation mode')
        self.observation_mode=observation_mode
        if observation_mode=='isaac':
            super().__init__(seed=seed,stage=stage,controller_factory=controller_factory,
                             motor_response=False,camera_factory=camera_factory)
        else:
            self.stage=stage;self.bridge=None;self.camera=None;self.camera_factory=camera_factory
            EcmEnv.__init__(self,seed=seed,controller_factory=controller_factory)

    def reset(self,seed=None):
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def _setup_robot(self):self.robot.reset_joint(dict(zip(self.active,self.QPOS_ECM)))

    def _body_object_id(self,body):
        return 0 if body in self.plane_bodies.values() else super()._body_object_id(body)

    def _get_obs(self):
        if self.observation_mode=='isaac':return super()._get_obs()
        view,projection=self.camera_matrices()
        centroid=centroid_projection(self.robot.state.body_q.numpy()[self.cube_bodies[0],:3],view,projection)
        obs=EcmEnv._get_obs(self)
        obs['observation']=np.r_[obs['observation'],0.,centroid,self.camera_controller.wz]
        obs['achieved_goal']=np.r_[centroid,self.camera_controller.wz]
        return obs

    def _is_success(self,achieved,desired):
        a,d=np.asarray(achieved),np.asarray(desired)
        # Preserve the source self-subtraction bug and resulting NaN behavior.
        return ((np.linalg.norm(a[...,:2]-d[...,:2],axis=-1)<self.DISTANCE_THRESHOLD)&
                (np.abs(a[...,2]-a[...,2])<self.MISORIENTATION_THRESHOLD)).astype(np.float32)

"""Experimental Dev MisOrient with source cube assets, RNG and auxiliary ECM APIs."""
import os
import numpy as np
import newton
import warp as wp
from .ecm_misorient import MisOrient
from .dev_ecm_reach import DevECMReach
from .dev_psm_rl import DevPsmRLMixin
from .psm import PsmEnv
from surgical_sim.assets import asset_path,asset_root
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from surgical_sim.tasks.dev_misorientation_scene import sample_scene


class DevMisOrient(MisOrient):
    ASSET_SOURCE='dev'
    QPOS_ECM=(0.,0.,.05,0.)
    ACTION_ECM_SIZE=3
    _add_asset=PsmEnv._add_asset
    _reset_ecm_pos=DevECMReach._reset_ecm_pos

    def __init__(self,seed=None,controller_factory=CoupledContactMotor):
        super().__init__(seed=seed,controller_factory=controller_factory)

    def reset(self,seed=None):
        self.RESET_SETTLE_STEPS=60 if self.robot is not None else 0
        return super().reset(seed=seed)

    def _scene(self,b):
        DevPsmRLMixin._add_ground(self,b)
        self.texture_order=sorted(name for name in os.listdir(asset_root('dev')/'cube/texture')
                                  if name.startswith('cube_tex') and name.endswith('.png'))
        self.initial_joints,self.cube_layout=sample_scene(self.rng,self.texture_order)
        self.cube_bodies=[]
        for i,row in enumerate(self.cube_layout):
            first_body=b.body_count;first_joint=b.joint_count;first_shape=b.shape_count
            bodies=self._add_asset(b,'cube/cube_vis.urdf',row['position'],scale=row['scale'])
            for j in range(first_body,b.body_count):b.body_label[j]=f'cube{i}/'+b.body_label[j].split('/')[-1]
            for j in range(first_joint,b.joint_count):b.joint_label[j]=f'cube{i}/'+b.joint_label[j].split('/')[-1]
            for j in range(first_shape,b.shape_count):
                if b.shape_flags[j]&newton.ShapeFlags.VISIBLE:
                    b.shape_color[j]=wp.vec3(row['color'])
                    b.surrol_shape_texture_overrides[j]=str(asset_path('cube/texture/'+row['texture'],'dev'))
            self.cube_bodies.append(bodies)
        self.source_bodies={0:self.plane_bodies,
            1:{name.split('/')[-1]:i for i,name in enumerate(b.body_label) if name.split('/')[-1].startswith('ecm_')},
            **{2+i:bodies for i,bodies in enumerate(self.cube_bodies)}}

    def _setup_robot(self):
        self.cam_nof=self.kinematics.forward({})['ecm_tip_link'].copy()
        self.robot.reset_joint(dict(zip(self.active,self.initial_joints)))

    def _set_action_ecm(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError('Expected finite auxiliary ECM action (3,)')
        return DevECMReach._apply_action(self,a)

    command_ecm=_set_action_ecm

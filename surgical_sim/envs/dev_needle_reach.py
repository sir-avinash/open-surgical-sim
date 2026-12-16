"""Experimental Dev NeedleReachRL scene and control.

Available through explicit Dev selection with the experimental gate.
This does not alias the main NeedleReach task or claim full physical parity.
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .psm import PsmEnv
from .needle_rings_scene import NeedleRingsScene
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.backends.source_needle import source_needle_motor
from .dev_psm_rl import DevPsmRLMixin


class DevNeedleReach(DevPsmRLMixin,PsmEnv):
    ASSET_SOURCE='dev'
    # Source puts the tray in obj_ids['fixed'], but loadURDF does not fix its
    # base. Its massive free articulation settles against the table.
    TRAY_FLOATING=True
    QPOS_ECM=(0.,.6,.04,0.)
    ACTION_ECM_SIZE=3
    command_ecm=NeedleRingsScene.command_ecm
    _set_action_ecm=NeedleRingsScene.command_ecm

    def __init__(self,seed=None,controller_factory=source_needle_motor):
        super().__init__(seed=seed,controller_factory=controller_factory)

    def _scene(self,b):
        super()._scene(b)
        # IDs from the pinned source load order; Newton body indices differ.
        arms={prefix:{name.split('/')[-1]:i for i,name in enumerate(b.body_label)
                      if name.split('/')[-1].startswith(prefix+'_')} for prefix in ('psm','ecm')}
        self.source_bodies={0:self.plane_bodies,1:arms['psm'],2:self.table_bodies,
                            4:arms['ecm'],5:self.tray_bodies,6:self.needle_bodies}

    def _make_robot(self):
        robot=NewtonRobot('psm',source='dev',robot_urdf=self.ROBOT_URDF,scale=self.SCALING,
            base_transform=wp.transform(self.base[:3,3],Rotation.from_matrix(self.base[:3,:3]).as_quat()),
            ecm_base_transform=wp.transform((.75,0,4.262),wp.quat_identity()),scene_builder=self._scene)
        ecm=np.array(self.QPOS_ECM);ecm[2]*=self.SCALING
        robot.reset_joint(dict(zip(('ecm_yaw_joint','ecm_pitch_end_joint',
                                    'ecm_main_insertion_joint','ecm_tool_joint'),ecm)))
        return robot

    def _reset_ecm_pos(self):
        ecm=np.array(self.QPOS_ECM);ecm[2]*=self.SCALING
        self.robot.reset_arm_joints('ecm',dict(zip(('ecm_yaw_joint','ecm_pitch_end_joint',
                                    'ecm_main_insertion_joint','ecm_tool_joint'),ecm)))

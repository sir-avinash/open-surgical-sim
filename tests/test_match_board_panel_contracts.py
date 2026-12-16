import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.tasks import match_board_panel_rl as port
from surgical_sim.tasks import match_board_rl
from surgical_sim.tasks.contracts import goal_distance

wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi


def classdef(path,name=None):
    return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and (name is None or n.name==name))


def methods(path,names,class_name=None,**extra):
    cls=classdef(path,class_name)
    body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in body}==set(names)
    scope={'np':np,'goal_distance':goal_distance,'wrap_angle':wrap,**extra}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),scope)
    return scope


def board_scope(poses):
    return dict(get_link_pose=lambda body,link:poses[body,link],
        p=SimpleNamespace(getEulerFromQuaternion=lambda q:Rotation.from_quat(q).as_euler('xyz'),
            resetBasePositionAndOrientation=lambda *a:None))


def random_poses(rng,board=200):
    poses={(board,link):(rng.uniform(-1,4,3),[0,0,0,1]) for link in range(18)}
    poses[0,-1]=(rng.uniform(-1,4,3),[0,0,0,1])
    angles=rng.uniform(-3,3,3);poses[0,0]=(rng.uniform(-1,4,3),Rotation.from_euler('xyz',angles).as_quat())
    poses[9,5]=(rng.uniform(-1,4,3),Rotation.from_euler('xyz',rng.uniform(-3,3,3)).as_quat())
    poses[board,1]=(np.array([1.,2.,3.]),[0,0,0,1]);poses[board,0]=(np.array([1.,2.-.125,3.]),[0,0,0,1])
    return poses




class PanelContractTests(unittest.TestCase):


    def test_waypoint_noise_draws_are_consumed_even_at_zero_amplitude(self):
        rng=np.random.RandomState(4);reference=np.random.RandomState(4)
        port.waypoints([1,2,3],[4,5,6],.2,.1,[7,8,9],.125,rng)
        reference.random_sample(3)
        np.testing.assert_array_equal(rng.rand(4),reference.rand(4))


    def test_invalid_shapes_are_rejected(self):
        with self.assertRaises(ValueError):port.observation(np.zeros(6),[0]*3,[0]*3,[0]*3,[0]*3,[0]*3,np.zeros(6))
        with self.assertRaises(ValueError):port.observation(np.zeros(7),[0]*3,[0]*3,[0]*3,[0]*3,[0]*3,np.zeros(3))
        with self.assertRaises(ValueError):port.observation(np.full(7,np.nan),[0]*3,[0]*3,[0]*3,[0]*3,[0]*3,np.zeros(6))


if __name__=='__main__':unittest.main()

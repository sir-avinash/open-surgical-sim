"""Synthetic-mask camera helper shared by tracking tests."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from pxr import Usd,UsdGeom
from surgical_sim.envs.dev_ecm_static_track import DevStaticTrack
from tests.test_needle_rings_view import ProjectionCamera


def synthetic_mask():
    mask=np.zeros((256,256),dtype=np.int32)
    mask[120:136,136:152]=2
    return mask


class SyntheticMaskCamera(ProjectionCamera):
    def __init__(self,stage,path):
        super().__init__(stage,path,256,256);self.mask=synthetic_mask()
    def capture(self):
        self.captures+=1
        return {'mask':self.mask.copy(),'synthetic':True}






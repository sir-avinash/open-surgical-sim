import hashlib
import json
import unittest
import numpy as np
from surgical_sim.assets import ROOT
from surgical_sim.softbody.dev_camera import DevScreenshotCamera


class DevCameraTests(unittest.TestCase):

    def test_invalid_base(self):
        for value in ([0,0],[0,np.nan,0],[0,0,np.inf]):
            with self.assertRaises(ValueError):DevScreenshotCamera.from_tissue_base(value)


if __name__=='__main__':unittest.main()

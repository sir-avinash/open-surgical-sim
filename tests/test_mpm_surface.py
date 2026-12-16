import ast
from pathlib import Path
from types import SimpleNamespace
import time
import unittest

import numpy as np
import skimage.measure

from surgical_sim.softbody.mpm import SurrolMPM
from surgical_sim.softbody.surface import reconstruct_surface


class SurfaceTests(unittest.TestCase):

    def test_empty_reset_and_invalid_fields(self):
        m = SurrolMPM.from_source(count=100, seed=4)
        self.assertEqual(reconstruct_surface(m).vertices.shape, (0,3))
        m.step(1); self.assertGreater(len(reconstruct_surface(m).vertices), 0)
        m.reset(m.positions()); self.assertEqual(len(reconstruct_surface(m).vertices), 0)
        for options in ({'scale':0}, {'smooth_scale':1}, {'base':[0,0,np.nan]}):
            with self.assertRaises(ValueError): reconstruct_surface(m, **options)
        m.grid_m.fill_(np.nan)
        with self.assertRaises(ValueError): reconstruct_surface(m)


if __name__ == '__main__': unittest.main()

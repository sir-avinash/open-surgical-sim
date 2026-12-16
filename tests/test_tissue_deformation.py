import ast
import os
from pathlib import Path
import unittest

import numpy as np
from surgical_sim.softbody.mpm import SurrolMPM
from surgical_sim.softbody.deformation import source_deformation
from surgical_sim.softbody.surface import reconstruct_surface


class DeformationTests(unittest.TestCase):

    def test_surface_option_and_empty_boundary(self):
        m=SurrolMPM.from_source(count=1000,seed=4)
        self.assertEqual(reconstruct_surface(m,with_deformation=True).deformation.shape,(0,))
        m.step(1)
        surface=reconstruct_surface(m,with_deformation=True)
        self.assertEqual(surface.deformation.shape,(len(surface.vertices),))
        self.assertTrue(np.isfinite(surface.deformation).all())
        self.assertIsNone(reconstruct_surface(m).deformation)
        for points in ([[-1,0,0]],[[63,0,0]],[[np.nan,0,0]]):
            with self.assertRaises(ValueError):source_deformation(m,points)
        self.assertEqual(source_deformation(m,np.empty((0,3))).shape,(0,))


if __name__=='__main__':unittest.main()

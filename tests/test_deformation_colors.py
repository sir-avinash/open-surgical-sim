import unittest
from pathlib import Path
import ast
import numpy as np
from matplotlib import colormaps
from surgical_sim.softbody.colors import source_deformation_colors


class ColorTests(unittest.TestCase):

    def test_invalid_values_and_no_input_mutation(self):
        values=np.array([300.,1000.,3600.]);before=values.copy()
        source_deformation_colors(values);np.testing.assert_array_equal(values,before)
        for bad in ([np.nan],[np.inf],[[1,2]]):
            with self.assertRaises(ValueError):source_deformation_colors(bad)


if __name__=='__main__':unittest.main()

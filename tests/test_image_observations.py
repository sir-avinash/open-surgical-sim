import unittest
import numpy as np
from surgical_sim.tasks.image_observations import mask_centroid


class ImageObservationTests(unittest.TestCase):
    def test_source_pixel_coordinate_convention(self):
        mask=np.full((5,7),-1,dtype=np.int32)
        mask[1:4,2:6]=0
        visible,centroid=mask_centroid(mask,0)
        self.assertTrue(visible)
        np.testing.assert_allclose(centroid,[0,-.2])
        # Border pixels use width/2 and height/2, not (width-1)/2.
        mask[:]=-1;mask[0,0]=3
        np.testing.assert_array_equal(mask_centroid(mask,3)[1],[-1,-1])

    def test_occlusion_and_absence(self):
        mask=np.full((10,10),-1,dtype=np.int32)
        mask[3:7,2:8]=4
        before=mask_centroid(mask,4)[1]
        mask[3:7,2:5]=8
        after=mask_centroid(mask,4)[1]
        self.assertGreater(after[0],before[0])
        visible,centroid=mask_centroid(mask,12)
        self.assertFalse(visible)
        self.assertTrue(np.isnan(centroid).all())
        with self.assertRaises(ValueError):mask_centroid(np.zeros((2,2,3)),0)

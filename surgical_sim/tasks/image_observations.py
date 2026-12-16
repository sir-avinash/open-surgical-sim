"""SurRoL main mask centroid convention, independent of the rendering backend."""
import numpy as np


def mask_centroid(mask, target):
    mask=np.asarray(mask)
    if mask.ndim!=2:raise ValueError('Expected a two-dimensional object-ID mask')
    y,x=np.nonzero(mask==target)
    if len(x)==0:return False,np.array([np.nan,np.nan])
    h,w=mask.shape
    return True,np.array([(x.mean()-w/2)/(w-w/2),(y.mean()-h/2)/(h-h/2)])

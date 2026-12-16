"""Pinned SurRoL main image-based tracking oracles (MIT).

These consume measured image centroids. They do not replace segmentation with
point projection or constitute a complete tracking environment.
"""
import numpy as np


def tracking_oracle(centroid, controller, *, mode='static'):
    if mode not in ('static','active'):raise ValueError(mode)
    centroid=np.asarray(centroid,float)
    if centroid.shape!=(2,) or not np.isfinite(centroid).all():raise ValueError('Expected a finite image centroid')
    u,v=centroid*256
    controller.homo_delta=np.array([[u],[v]])
    threshold=1 if mode=='static' else 8
    if np.linalg.norm(controller.homo_delta)<threshold and abs(controller.wz)<.1:
        return np.zeros(3)
    focal=128/np.tan(np.deg2rad(60)/2)
    interaction=np.array([[-focal,0,u],[0,-focal,v]])
    action=.5*(np.linalg.pinv(interaction)@controller.homo_delta).ravel()/.01
    if np.abs(action).max()>1:action/=np.abs(action).max()
    return action*(.8 if mode=='static' else 1)

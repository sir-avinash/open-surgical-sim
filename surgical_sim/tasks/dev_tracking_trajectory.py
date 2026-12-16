"""Pinned Dev tracking curve: 1750 samples and a left-biased x partition."""
from .tracking_trajectory import TrackingTrajectory


class DevTrackingTrajectory(TrackingTrajectory):
    X_BOUNDARY_OFFSETS=(-.5,-.3)

    def __init__(self,workspace_limits,num_points=1750,seed=1024,rng=None):
        super().__init__(workspace_limits,num_points=num_points,seed=seed,rng=rng)

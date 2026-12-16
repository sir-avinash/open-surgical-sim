"""SurRoL main ActiveTrack dynamic cube layout (MIT)."""
import numpy as np
from .static_track_scene import COLORS


def sample_active_cubes(rng, target_xy):
    position=np.r_[target_xy,.05]
    rotation=rng.uniform(np.deg2rad([0,0,-90]),np.deg2rad([0,0,90]))
    result=[dict(position=position,rotation=rotation,accepted=True,color=COLORS[0])]
    accepted=[position]
    for i in range(18):
        rotation=rng.uniform([0,0,-3.14],[0,0,3.14]);success=False
        for _ in range(100):
            position=np.array([rng.uniform(-.5,.6),rng.uniform(-.4,.4),rng.uniform(.05,.05)])
            if all(np.linalg.norm(position-other)>=.12 for other in accepted):
                success=True;accepted.append(position);break
        if not success:position=np.array([0,0,.05]);rotation=np.zeros(3)
        result.append(dict(position=position,rotation=rotation,accepted=success,color=COLORS[1+i//2]))
    return result

"""Pinned manual needle_pick_soft example layout (Dev cb797f3, MIT Med-AIR).

A scene description, not an environment. Coordinates follow the source's
scale-five world, including its later unconditional needle move to the origin.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class DevTissueLayout:
    workspace: np.ndarray
    initial_wrist_position: np.ndarray
    initial_wrist_rotation: np.ndarray
    needle_saved_position: np.ndarray
    needle_initial_rotation: np.ndarray
    tissue_base: np.ndarray
    goal: np.ndarray
    needle_interactive_position: tuple = (0.,0.,0.)
    needle_interactive_rotation: tuple = (0.,0.,0.,1.)
    needle_reset_rotation: tuple = (0.,0.,0.,1.)
    robot_scale: float = 5.
    tissue_scale: float = 1.
    young: float = 10000.
    poisson: float = .2
    particles: int = 24000

    @classmethod
    def sample(cls, seed=None):
        rng=np.random.RandomState(seed)
        workspace=(np.array([[.50,.60],[-.05,.05],[.675,.745]])+np.array([0,0,.0102])[:,None])*5
        yaw=(rng.rand()-.5)*np.pi
        position=np.array([workspace[0].mean()+(rng.rand()-.5)*.1,
                           workspace[1].mean()+(rng.rand()-.5)*.1+.1,
                           workspace[2,0]+.01])
        return cls(workspace=workspace,
            initial_wrist_position=np.array([workspace[0,0],workspace[1,1],workspace[2].mean()]),
            initial_wrist_rotation=np.array([.5,.5,-.5,-.5]),
            needle_saved_position=position,
            needle_initial_rotation=Rotation.from_euler('z',yaw).as_quat(),
            tissue_base=position-np.array([.4,.2,.1]),
            goal=np.array([workspace[0].mean()-.1,workspace[1].mean()+.2,workspace[2,1]-.05]))

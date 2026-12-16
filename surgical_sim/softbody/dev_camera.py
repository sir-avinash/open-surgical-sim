"""Pinned Dev needle_pick_soft screenshot camera (not the ECM camera)."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DevScreenshotCamera:
    eye: np.ndarray
    target: np.ndarray
    width: int = 1024
    height: int = 1024
    vertical_fov: float = 50.
    near: float = .01
    far: float = 20.

    @classmethod
    def from_tissue_base(cls, base):
        base = np.asarray(base, dtype=float)
        if base.shape != (3,) or not np.isfinite(base).all():
            raise ValueError('Expected a finite tissue base position')
        return cls(base + [.8, .3, .5], base + [0., .3, 0.])

    def matrices(self):
        forward = self.target - self.eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, [-1., 0., .5])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        view = np.eye(4)
        view[:3, :3] = [right, up, -forward]
        view[:3, 3] = -view[:3, :3] @ self.eye
        focal = 1 / np.tan(np.deg2rad(self.vertical_fov) / 2)
        projection = np.zeros((4, 4))
        projection[0, 0] = focal / (self.width / self.height)
        projection[1, 1] = focal
        projection[2, 2] = (self.far + self.near) / (self.near - self.far)
        projection[2, 3] = 2 * self.far * self.near / (self.near - self.far)
        projection[3, 2] = -1
        return view, projection

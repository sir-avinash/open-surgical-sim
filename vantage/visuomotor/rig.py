"""Fixed calibrated stereo rig. Constants chosen from a pixel-error budget for the needle and ring sizes."""
import numpy as np

LOOK_AT = np.array([2.75, 0.0, 3.56])   # centre of the two PSM workspaces (robot configuration)
ELEVATION_DEG = 45.0
DISTANCE = 1.35
VFOV_DEG = 30.0
WIDTH, HEIGHT = 1440, 1080
BASELINE = 0.12


class Camera:
    """Pinhole camera, OpenCV convention (x right, y down, z forward). Pixel coordinates are array indices."""
    def __init__(self, eye, R_wc, f_px, width, height):
        self.eye = np.asarray(eye, float)
        self.R = np.asarray(R_wc, float)
        self.f = float(f_px)
        self.width, self.height = int(width), int(height)
        self.cx, self.cy = width / 2. - .5, height / 2. - .5

    def project(self, points):
        c = (np.asarray(points, float) - self.eye) @ self.R
        z = np.maximum(c[..., 2], 1e-6)
        return np.stack([self.f * c[..., 0] / z + self.cx, self.f * c[..., 1] / z + self.cy], -1)

    def ray(self, uv):
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - self.cx) / self.f, (uv[..., 1] - self.cy) / self.f, np.ones(uv.shape[:-1])], -1) @ self.R.T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def look_at(eye, target):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0., 0., 1.])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f], axis=1)


def stereo_rig(baseline=BASELINE):
    el = np.radians(ELEVATION_DEG)
    centre = LOOK_AT + DISTANCE * np.array([np.cos(el), 0., np.sin(el)])
    R = look_at(centre, LOOK_AT)
    f = HEIGHT / 2. / np.tan(np.radians(VFOV_DEG) / 2.)
    return [Camera(centre + s * baseline / 2. * R[:, 0], R, f, WIDTH, HEIGHT) for s in (-1., 1.)]


def triangulate(cams, uvs):
    """Least-squares intersection of the viewing rays."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for cam, uv in zip(cams, uvs):
        d = cam.ray(uv)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ cam.eye
    return np.linalg.solve(A, b)

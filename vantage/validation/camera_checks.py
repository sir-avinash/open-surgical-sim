"""Camera-relative tool orientation check for demonstrations.

Constraint (from reviewing oracle demonstration videos): a surgeon cannot comfortably
manipulate with an instrument whose tip points toward the viewer. With v the
camera forward (viewing) direction and t the instrument tip direction (shaft
axis from the wrist toward the jaws), require angle(t, v) <= limit. angle 0 means
the tip points straight away from the viewer, 90 degrees is perpendicular to the
view, above 90 means the tip points toward the camera.

Reusable by the scope-pose sampler: any candidate scope pose is acceptable only if
`episode_summary` for the demonstration passes.
"""
import numpy as np

LIMIT_DEG = 90.
MARGIN_DEG = 80.  # preferred margin
# The rollout view (vantage/rendering/presentation.py) keeps the horizontal bearing of the
# task's external camera (eye on +x of the target, 30 deg elevation) and raises the elevation
# to at least 45 deg. Copied here so this module does not import the rendering layer.
ROLLOUT_ELEVATION_MIN = np.deg2rad(45.)
EXTERNAL_CAMERA_ELEVATION = np.pi / 6


def rollout_camera_forward():
    """Viewing direction (unit, world frame) of the rollout video camera."""
    direction = np.array([np.cos(EXTERNAL_CAMERA_ELEVATION), 0., np.sin(EXTERNAL_CAMERA_ELEVATION)])
    if np.arcsin(direction[2]) < ROLLOUT_ELEVATION_MIN:
        h = direction[:2] / np.linalg.norm(direction[:2])
        direction = np.r_[np.cos(ROLLOUT_ELEVATION_MIN) * h, np.sin(ROLLOUT_ELEVATION_MIN)]
    return -direction


def forward_from_eye_target(eye, target):
    f = np.asarray(target, float) - np.asarray(eye, float)
    return f / np.linalg.norm(f)


def tool_view_angle(tool_tip_dir, camera_forward):
    """Angle in degrees between the tool tip direction and the camera forward vector."""
    t = np.asarray(tool_tip_dir, float); v = np.asarray(camera_forward, float)
    c = float(t @ v / (np.linalg.norm(t) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(np.clip(c, -1., 1.))))


def tool_axes(robot):
    """World-frame unit vectors per arm: shaft (RCM -> wrist), jaw tip direction, jaw hinge, jaw opening.

    shaft: remote-centre (pitch_end) to tool_roll origin; the long tube.
    jaw: wrist (tool_yaw origin) to tool tip, local +y of tool_yaw_link (URDF tip joint).
    hinge: jaw joint axis, local z. opening: local x, the direction the jaws separate in.
    """
    from scipy.spatial.transform import Rotation
    out = []
    for p in ('psm', 'psm2'):
        if f'{p}_pitch_end_link' not in robot.bodies:continue  # single-arm tasks
        rcm = robot.link_pose(f'{p}_pitch_end_link')[:3]
        roll = robot.link_pose(f'{p}_tool_roll_link')[:3]
        yaw = robot.link_pose(f'{p}_tool_yaw_link')
        R = Rotation.from_quat(yaw[3:]).as_matrix()
        unit = lambda x: x / np.linalg.norm(x)
        out.append({'shaft': unit(roll - rcm), 'jaw': unit(R[:, 1]), 'hinge': unit(R[:, 2]), 'opening': unit(R[:, 0])})
    return out


def step_angles(robot, camera_forward):
    """Per arm angles (deg) to the camera forward for shaft, jaw, hinge and opening axes."""
    rows = []
    for ax in tool_axes(robot):
        rows.append({k: tool_view_angle(v, camera_forward) for k, v in ax.items()})
    return rows


def episode_summary(angle_rows, limit=LIMIT_DEG, keys=('shaft', 'jaw')):
    """angle_rows: list over steps of per-arm dicts from step_angles.

    A step violates if any arm's tip axis (shaft or jaw) exceeds `limit`.
    """
    worst = np.array([[max(arm[k] for k in keys) for arm in step] for step in angle_rows])  # steps x arms
    per_step = worst.max(1)
    out = {'steps': int(len(per_step)), 'max_angle_deg': float(per_step.max()),
           'fraction_over_limit': float((per_step > limit).mean()),
           'fraction_over_margin': float((per_step > MARGIN_DEG).mean()),
           'limit_deg': limit, 'ok': bool(per_step.max() <= limit)}
    for k in ('shaft', 'jaw', 'hinge', 'opening'):
        a = np.array([[arm[k] for arm in step] for step in angle_rows])
        out[f'{k}_angle_deg'] = {'min': float(a.min()), 'mean': float(a.mean()), 'max': float(a.max()),
                                 'fraction_over_limit': float((a.max(1) > limit).mean())}
    return out

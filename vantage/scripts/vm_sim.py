"""Simulator side of the NeedleRings visuomotor program: stereo rendering and the robot's own kinematics.

Only `observe()` output ever reaches the controller: two RGB images, two tool-yaw-link poses, two jaw angles.
Depth and segmentation produced by the camera annotators are discarded here.
"""
import functools
import numpy as np

SIM_ARMS = ('psm', 'psm2')


class StereoView:
    def __init__(self, env, seed, *, surface='black'):
        import omni.usd
        from pxr import Gf
        from vantage.rendering import presentation as look
        from surgical_sim.rendering.isaac_camera import IsaacEcmCamera
        from vantage.tasks import needle_rings_regrasp as task
        from vantage.visuomotor import rig
        stage = omni.usd.get_context().get_stage()
        self.env = env
        self.cams = rig.stereo_rig()
        factory = functools.partial(IsaacEcmCamera, vertical_fov=rig.VFOV_DEG)
        self.view = task.NeedleRingsRegraspView(env, stage, width=rig.WIDTH, height=rig.HEIGHT, camera_factory=factory)
        self.right = IsaacEcmCamera(stage, path=self.view.root + '/ECMRight', width=rig.WIDTH, height=rig.HEIGHT, vertical_fov=rig.VFOV_DEG)

        def usd(cam):
            m = np.eye(4)
            m[:3, :3] = cam.R @ np.diag([1., -1., -1.])   # OpenCV camera axes -> USD camera axes
            m[:3, 3] = cam.eye
            return Gf.Matrix4d(m.T.tolist())
        self.right.transform.Set(usd(self.cams[1]))
        self.view._sync_camera = lambda: self.view.camera.transform.Set(usd(self.cams[0]))
        sample = look.sample_surface(surface, seed)
        look.apply_materials(self.view, env, sample)
        self.view.post_materials(sample)
        light = look.add_headlight(stage, self.view.root, distance=rig.DISTANCE)
        mid = (self.cams[0].eye + self.cams[1].eye) / 2.
        light.Set(Gf.Vec3d(*(mid - self.cams[0].R[:, 1] * .1 * rig.DISTANCE)))
        self.surface = sample

    def images(self):
        left = self.view.capture()['rgb']
        right = np.asarray(self.right.annotators['rgb'].get_data())[..., :3].copy()
        return [np.ascontiguousarray(left), right]

    def close(self):
        self.right.close()
        self.view.close()


def kinematics(env):
    q = env.robot.measured_joints()
    eef = [np.asarray(env.robot.link_pose(p + '_tool_yaw_link'), float) for p in SIM_ARMS]
    jaw = [float(-q[p + '_tool_gripper1_joint'] + q[p + '_tool_gripper2_joint']) for p in SIM_ARMS]
    return eef, jaw


def ground_truth(env):
    """EVALUATION ONLY. Never passed to the controller."""
    c, _ = env.needle_frame()
    rc, ra = env.ring_geometry()
    pose = env._needle_pose('waypoint_0')
    return {'needle_c': np.asarray(c, float), 'needle_q': np.asarray(pose[3:], float), 'ring_c': np.asarray(rc, float), 'ring_a': np.asarray(ra, float),
            'goal': np.asarray(env.goal, float), 'holder': int(env.holder()), 'welds': sorted(getattr(env, 'welds', {}))}

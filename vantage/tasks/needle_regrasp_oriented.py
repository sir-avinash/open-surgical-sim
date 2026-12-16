"""NeedleRegrasp with the whole workspace turned 180 degrees about the vertical axis.

Why: in the source layout both PSM bases sit at x=0.05 and the jaws approach the
workspace along +x, i.e. toward the rollout camera (eye on +x looking down toward -x).
A real surgeon would not hold instruments pointing at the viewer. The task geometry is
rotated rigidly (Rz(pi) about x = WORLD_PIVOT_X) so instruments enter from the camera
side and point away from it. Nothing in the physics changes: the table, both arms with
their remote centres and locked wrist angles, the needle, the workspace boxes, the reset
grasp and the oracle waypoints are all mapped by the same rigid motion (a symmetry), and
success is still the source predicate on (needle centre, goal).

The camera layer is untouched; the oracle (inherited) is unchanged because it works on
world-frame observations and waypoints that are built here already rotated.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.needle_regrasp_bimanual import NeedleRegrasp
from surgical_sim.robots.psm_pair import PsmPair
from surgical_sim.robots.kinematics import UrdfKinematics
from surgical_sim.assets import asset_path
from surgical_sim.backends.world_target import WorldTarget
from surgical_sim.backends.bounded_weld import BoundedWeld
import warp as wp
from surgical_sim.warp_cache import warp_cache_dir
wp.config.kernel_cache_dir = warp_cache_dir()

Q_TURN = Rotation.from_euler('z', np.pi)  # rotation part of the world turn
WORLD_PIVOT_X = .5  # unscaled; the table centre, so the table stays where it was


def turn_point(p, scale):
    """Rigid map (x, y, z) -> (2*pivot*s - x, -y, z); an involution."""
    p = np.asarray(p, float)
    return np.r_[2 * WORLD_PIVOT_X * scale - p[0], -p[1], p[2]]


def turn_quat(q):
    return (Q_TURN * Rotation.from_quat(q)).as_quat()


class OrientedPsmPair(PsmPair):
    """PsmPair whose bases, locked wrist angles and reset orientation are turned by Rz(pi)."""

    def __init__(self, scale=5., workspace_limits=None, mode='yaw', scene_builder=None, controller_factory=None):
        from surgical_sim.backends.newton_robot import NewtonRobot
        if mode != 'pitch':raise ValueError('oriented pair supports the pitch mode used by NeedleRegrasp')
        self.scale = scale; self.mode = mode
        self.workspace = (np.asarray(workspace_limits, float) + np.array([0, 0, .0102])[None, :, None]) * scale
        self.bases = []; self.kinematics = []; self.locked_angles = []; self.tip_to_eef = []
        transforms = []
        for y, yaw in [(.24, -110), (-.24, -70)]:
            base = np.eye(4)
            base[:3, 3] = turn_point(np.array([.05, y, .8524]) * scale, scale)
            rotation = Q_TURN * Rotation.from_euler('z', np.deg2rad(yaw))
            base[:3, :3] = rotation.as_matrix(); self.bases.append(base)
            transforms.append(wp.transform(base[:3, 3], rotation.as_quat()))
            kin = UrdfKinematics(asset_path(self.ROBOT_URDF, self.ASSET_SOURCE), scale=scale, base_pose=base)
            self.kinematics.append(kin)
            fk = kin.forward({})
            self.tip_to_eef.append(np.linalg.inv(fk['psm_tool_tip_link']) @ fk['psm_tool_yaw_link'])
            initial = Rotation.from_matrix(fk['psm_tool_yaw_link'][:3, :3]).as_euler('xyz')
            wrap = lambda t: (t + np.pi) % (2 * np.pi) - np.pi
            # Source locks [0,pitch,-pi/2] / [-pi,pitch,pi/2]; Rz(pi) only adds pi to the yaw entry.
            pitch_lock = [0, initial[1], wrap(-np.pi / 2 + np.pi)] if not self.locked_angles else [-np.pi, initial[1], wrap(np.pi / 2 + np.pi)]
            self.locked_angles.append(np.array(pitch_lock))
        self.robot = NewtonRobot('psm', source=self.ASSET_SOURCE, robot_urdf=self.ROBOT_URDF, scale=scale,
            base_transform=transforms[0], secondary_base_transform=transforms[1], scene_builder=scene_builder)
        positions = [[self.workspace[0, 0, 0], self.workspace[0, 1, 1], self.workspace[0, 2, 1]],
                     [self.workspace[1, 0, 0], self.workspace[1, 1, 0], self.workspace[1, 2, 1]]]
        self.reset_positions(positions)
        if controller_factory is not None:controller_factory(self.robot)

    def reset_positions(self, positions, orientation=None):
        if orientation is None:orientation = turn_quat((.5, .5, -.5, -.5))
        super().reset_positions(positions, orientation)


class NeedleRegraspOriented(NeedleRegrasp):
    """Source NeedleRegrasp physics and predicate, layout turned so tools point away from the camera."""

    def _scene(self, b):
        s = self.SCALING
        self.table_bodies = self._add_asset(b, 'table/table.urdf', turn_point(np.array([.5, 0, .001]) * s, s), Q_TURN.as_quat())
        self.needle_bodies = self._add_asset(b, self.NEEDLE_URDF, turn_point([.01 * s, 0, 0], s), floating=True)
        self._add_ground(b)

    def _make_pair(self):
        # Workspace boxes turned: x -> 2*pivot - x (range swapped), y -> -y.
        def turned(box):
            (x0, x1), (y0, y1), z = box[0], box[1], box[2]
            return [[2 * WORLD_PIVOT_X - x1, 2 * WORLD_PIVOT_X - x0], [-y1, -y0], list(z)]
        stock = [[[.55, .6], [.01, .08], [.695, .745]], [[.55, .6], [-.08, -.01], [.695, .745]]]
        return OrientedPsmPair(scale=self.SCALING, mode='pitch', scene_builder=self._scene,
            workspace_limits=[turned(b) for b in stock], controller_factory=self.controller_factory)

    def reset(self, seed=None):
        s = self.SCALING
        if seed is not None:self.rng = np.random.RandomState(seed)
        self.pair = self._make_pair()
        self.robot = self.pair.robot
        self.pair.reset_positions(self.pair.workspace.mean(axis=2))
        self.workspace_limits1, self.workspace_limits2 = self.pair.workspace
        model = self.robot.solver.mj_model; mapping = self.robot.solver.mjc_body_to_newton.numpy()[0]
        self._needle_native = int(np.flatnonzero(mapping == self.needle_bodies['baseLink'])[0])
        self._jaws = [[model.body(f'{prefix}_{prefix}_tool_gripper{j}_link').id for j in (1, 2)] for prefix in self.pair.prefixes]
        self._activated = -1; self._contact_constraint = None; self.attachments = []; self.grasp_events = []; self.elapsed_steps = 0
        self.reset_attempts = []
        w = self.workspace_limits1; span = (w[:, 1] - w[:, 0]) / 3
        for attempt in range(self.max_init_attempts):
            self._release_arm(0)
            self.robot.command({'psm_tool_gripper1_joint': -np.deg2rad(40)})
            self._settle(120)
            pos = self.rng.uniform(w[:, 0] + span, w[:, 1] - span)
            pitch = self.rng.uniform(-105., -75.)
            quat = turn_quat(Rotation.from_euler('xyz', [-90, pitch, 90], degrees=True).as_quat())
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'], pos, quat)
            waypoint = self.robot.state.body_q.numpy()[self.needle_bodies['waypoint_5']].copy()
            angles = (Q_TURN.inv() * Rotation.from_quat(waypoint[3:])).as_euler('xyz', degrees=True)  # source-frame angles
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'], turn_point([0, 0, .01 * s], s), [0, 0, 0, 1])
            tip_quat = turn_quat(Rotation.from_euler('xyz', [90, -90 - angles[1], 90], degrees=True).as_quat())
            target = self.pair.eef_from_tip(waypoint[:3] + Q_TURN.apply([.0015 * s, 0, 0]), tip_quat)
            measured = self.robot.measured_joints()
            ik = self.pair.kinematics[0].inverse('psm_tool_yaw_link', target, self.pair.active, [measured[n] for n in self.pair.active])
            record = {'attempt': attempt + 1, 'position': pos.tolist(), 'pitch_deg': pitch, 'ik_success': bool(ik['success'])}
            self.reset_attempts.append(record)
            if not ik['success']:continue
            self.robot.command(ik['positions']); self._settle(240)
            self.robot.reset_free_body_pose(self.needle_bodies['baseLink'], pos, quat)
            fixed = WorldTarget(self.robot, self.robot.bodies['psm_base_link'], self.needle_bodies['baseLink'], pos)
            fixed.set_target(pos, quat)
            self.robot.command({'psm_tool_gripper1_joint': 0.}); self._settle(120); fixed.release()
            record['jaw_contacts'] = self.jaw_contacts(0)
            if all(record['jaw_contacts']):
                self._activated = 0
                self._contact_constraint = BoundedWeld(self.robot, self.robot.bodies['psm_tool_yaw_link'], self.needle_bodies['baseLink'], max_force=20.)
                self.attachments.append(self._contact_constraint)
            self._settle(240)
            if self._activated >= 0 and not any(self.jaw_contacts(0)):self._release_arm(0)
            record['retained'] = self._activated >= 0
            if record['retained']:break
        else:raise RuntimeError(f'NeedleRegraspOriented reset failed after {self.max_init_attempts} physical attempts: {self.reset_attempts}')
        self.grasp_events.append({'event': 'reset_grasp', 'arm': 0, 'step': 0})
        self._settle(self.RESET_SETTLE_STEPS)
        self.goal = self._sample_goal(); self._sample_goal_callback()
        return self._get_obs()

    def _sample_goal_callback(self):
        # Source waypoint construction in the source frame, then mapped by the world turn.
        s = self.SCALING; poses = self.robot.state.body_q.numpy()
        obj1 = turn_point(poses[self.needle_bodies['waypoint_5'], :3], s); obj2 = turn_point(poses[self.needle_bodies['waypoint_4'], :3], s)
        distance = np.linalg.norm(obj1 - obj2); x, z = obj1[0], obj1[2]
        goal_src = turn_point(self.goal, s)
        q1 = Rotation.from_euler('xyz', [90, -30, 90], degrees=True).as_quat()
        q2 = Rotation.from_euler('xyz', [90, -150, 90], degrees=True).as_quat()
        def pose(a, b, j1, j2):
            p1 = self.pair.eef_from_tip(turn_point(a, s), turn_quat(q1), 0)[:3, 3]
            p2 = self.pair.eef_from_tip(turn_point(b, s), turn_quat(q2), 1)[:3, 3]
            return np.r_[p1, -np.pi / 6, j1, p2, -np.pi / 6, j2]
        a0 = [x + .002 * s, distance / 2, z]; b0 = [x - .002 * s, -distance / 2, z]
        a1 = [x, distance / 2, z]; b1 = [x + .002 * s, -distance / 2, z]
        a4 = [x - .005 * s, distance / 2 + .01 * s, z]; b4 = [x + .005 * s, -distance / 2, z]
        self._waypoints = [pose(a0, b0, -.8, .8), pose(a1, b1, -.8, .8), pose(a1, b1, -.8, -.8),
                           pose(a1, b1, .8, -.8), pose(a4, b4, .8, -.8), pose(a4, goal_src, .8, -.8)]

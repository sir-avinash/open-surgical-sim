"""Newton scene with selectable instruments, scope and rigid assets; IK teleoperation and contact readout."""
from dataclasses import dataclass, field

import mujoco
import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from surgical_sim.assets import asset_path
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.robots.kinematics import UrdfKinematics
from . import assets as scene_assets
from .catalog import (ASSETS, INSTRUMENTS, MATERIALS, SCALE, SCOPES, TABLE_TOP, WORK_CENTER)
from .motor import StudioMotor

ARM_BASES = [(.24, -110.), (-.24, -70.)]          # source PSM1/PSM2 placements (y, yaw degrees)
TIP_BOX = np.array([[2.35, 3.2], [-.45, .45], [TABLE_TOP + .002, TABLE_TOP + .5]])
HOME_TIPS = [(2.75, .2, TABLE_TOP + .3), (2.75, -.2, TABLE_TOP + .3)]
JAW_OPEN = np.deg2rad(40.)
ACTIVE = ['psm_' + n + '_joint' for n in ('yaw', 'pitch_end', 'main_insertion', 'tool_roll', 'tool_pitch', 'tool_yaw')]
ECM_INITIAL = {'yaw': 0., 'pitch_end': .6, 'main_insertion': .2, 'tool': 0.}
ECM_FOLLOWERS = {'pitch_front': 1., 'pitch_bottom': -1., 'pitch_top': -1., 'pitch_back': 1.}
EULER_HOME = Rotation.from_quat((.5, .5, -.5, -.5)).as_euler('xyz')


@dataclass
class PlacedAsset:
    key: str
    material: str = 'rigid'
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    pin: str = 'none'          # deformables: pin the 'left', 'right' or 'both' ends to the table


@dataclass
class SceneSpec:
    instrument: str = 'needle_driver'
    arms: int = 2
    scope: str = 'ecm_0'
    assets: list = field(default_factory=list)
    seed: int = 0
    arm_force_limit: float = 100000.
    jaw_torque_limit: float = .25

    def validate(self):
        if self.instrument not in INSTRUMENTS or self.scope not in SCOPES:
            raise ValueError('Unknown instrument or scope')
        if self.arms not in (1, 2):
            raise ValueError('Choose one or two arms')
        for a in self.assets:
            if a.key not in ASSETS or a.material not in MATERIALS:
                raise ValueError(f'Unknown asset or material: {a.key}/{a.material}')
            if a.material != 'rigid' and not ASSETS[a.key].deformable:
                raise ValueError(f'{a.key} cannot be deformable')
            if a.pin not in ('none', 'left', 'right', 'both'):
                raise ValueError(f'Unknown pin option: {a.pin}')
        return self


class Arm:
    """One PSM: IK from a tip target (position, yaw, opening) to joint commands."""
    def __init__(self, index, instrument):
        y, yaw = ARM_BASES[index]
        self.index = index
        self.prefix = ('psm', 'psm2')[index]
        self.instrument = instrument
        self.base = np.eye(4)
        self.base[:3, 3] = np.array([.05, y, .8524]) * SCALE
        self.base[:3, :3] = Rotation.from_euler('z', np.deg2rad(yaw)).as_matrix()
        self.kin = UrdfKinematics(asset_path(instrument.urdf, instrument.source), scale=SCALE, base_pose=self.base)
        home = self.kin.forward({})
        # Tip offset expressed in the wrist (yaw link) frame; fixed by the URDF.
        self.tip_in_wrist = (np.linalg.inv(home['psm_tool_yaw_link']) @ home['psm_tool_tip_link'])[:3, 3]
        self.tip = np.array(HOME_TIPS[index], float)
        self.yaw = 0.
        self.open = 0. if instrument.jaw_locked else 1.
        self.seed = [0., 0., .1 * SCALE, 0., 0., 0.]
        self.reachable = True
        self.offset = np.zeros(3)

    def wrist_target(self, tip, yaw):
        angles = EULER_HOME.copy()
        angles[2] += yaw
        rotation = Rotation.from_euler('xyz', angles).as_matrix()
        target = np.eye(4)
        target[:3, :3] = rotation
        target[:3, 3] = np.asarray(tip) - rotation @ self.tip_in_wrist
        return target

    def solve(self, tip, yaw, seed=None):
        ik = self.kin.inverse('psm_tool_yaw_link', self.wrist_target(tip, yaw), ACTIVE, self.seed if seed is None else seed)
        return ik

    def joint_commands(self, positions, open_fraction):
        names = {n.replace('psm_', self.prefix + '_', 1): v for n, v in positions.items()}
        jaw = 0. if self.instrument.jaw_locked else JAW_OPEN * float(np.clip(open_fraction, 0., 1.))
        names[self.prefix + '_tool_gripper1_joint'] = -jaw / 2
        return names


class Rig:
    def __init__(self, spec):
        self.spec = spec.validate()
        self.instrument = INSTRUMENTS[spec.instrument]
        self.scope_spec = SCOPES[spec.scope]
        self.arms = [Arm(i, self.instrument) for i in range(spec.arms)]
        self.rigid_assets = []
        self.ecm = {}
        transforms = [wp.transform(a.base[:3, 3], Rotation.from_matrix(a.base[:3, :3]).as_quat()) for a in self.arms]
        self.robot = NewtonRobot('psm', scale=SCALE, base_transform=transforms[0],
                                 secondary_base_transform=transforms[1] if spec.arms == 2 else None,
                                 scene_builder=self._scene)
        self.motor = StudioMotor(self.robot, arm_force_limit=spec.arm_force_limit, jaw_torque_limit=spec.jaw_torque_limit)
        self._index_scope()
        self._body_names = list(self.robot.builder.body_label)
        self._mj_body_map = self.robot.solver.mjc_body_to_newton.numpy()[0]
        self.reset_arms()
        self.set_scope(self.scope_start())

    # ---- scene construction -------------------------------------------------
    def _scene(self, b):
        b.add_ground_plane(height=-.001)
        scene_assets.add_urdf(b, 'table/table.urdf', 'dev', np.array([.5, 0, .001]) * SCALE, prefix='table')
        if self.scope_spec.ecm_body:
            self._add_ecm(b)
        for n, placed in enumerate(self.spec.assets):
            if placed.material != 'rigid':
                continue                      # deformable assets live in the MPM domain
            self._add_rigid(b, n, placed)

    def _add_ecm(self, b):
        start, first_joint = b.body_count, b.joint_count
        scene_assets.add_urdf(b, 'ecm/ecm.urdf', 'dev', np.array([.15, 0, .8524]) * SCALE, prefix='ecm')
        initial = self.scope_start()
        for j in range(first_joint, b.joint_count):
            if b.joint_type[j] == newton.JointType.FIXED:
                continue
            name = b.joint_label[j].split('/')[-1][4:-6]            # ecm_<name>_joint
            value = initial.get(name, ECM_FOLLOWERS.get(name, 0.) * initial['pitch_end'])
            q, d = b.joint_q_start[j], b.joint_qd_start[j]
            b.joint_q[q] = value
            b.joint_target_pos[d] = value
            b.joint_target_ke[d] = 40000. if b.joint_type[j] == newton.JointType.PRISMATIC else 4000.
            b.joint_target_kd[d] = 400.

    def scope_start(self):
        """Initial scope joints. An angled scope is held with its shaft pitched further by the tilt, so the
        angled view still lands on the work area (a 30 degree scope looks 30 degrees below its shaft)."""
        start = dict(ECM_INITIAL)
        start['pitch_end'] = ECM_INITIAL['pitch_end'] + np.deg2rad(self.scope_spec.tilt_deg)
        return start

    def _add_rigid(self, b, n, placed):
        asset = ASSETS[placed.key]
        x, y = WORK_CENTER[0] + placed.x, WORK_CENTER[1] + placed.y
        rotation = Rotation.from_euler('z', placed.yaw).as_quat()
        prefix = f'asset{n}_{placed.key}'
        material = MATERIALS[placed.material]
        if asset.kind == 'urdf':
            z = 3.3755 if asset.fixed else TABLE_TOP + .12
            bodies = scene_assets.add_urdf(b, asset.path, asset.source, [x, y, z], rotation, floating=not asset.fixed,
                                           scale=asset.scale, prefix=prefix)
        elif asset.kind == 'mesh':
            z = TABLE_TOP + .15
            bodies = scene_assets.add_urdf(b, asset.path, asset.source, [x, y, z], rotation, floating=True,
                                           scale=asset.scale, prefix=prefix)
        else:
            size = asset.size
            height = size[2] if asset.kind in ('block', 'sheet', 'strip') else size[0]
            bodies = scene_assets.add_primitive(b, asset.kind, size, [x, y, TABLE_TOP + height / 2 + .02], rotation,
                                                mu=material.friction, prefix=prefix)
        self.rigid_assets.append({'index': n, 'key': placed.key, 'label': asset.label, 'prefix': prefix, 'bodies': bodies})

    def _index_scope(self):
        b = self.robot.builder
        self.ecm = {}
        for j, label in enumerate(b.joint_label):
            if label.startswith('ecm/') and b.joint_type[j] != newton.JointType.FIXED:
                self.ecm[label.split('/')[-1][4:-6]] = (b.joint_q_start[j], b.joint_qd_start[j], b.joint_limit_lower[b.joint_qd_start[j]],
                                                        b.joint_limit_upper[b.joint_qd_start[j]])
        self.scope_q = self.scope_start()
        self.ecm_bodies = {l.split('/')[-1]: i for i, l in enumerate(b.body_label) if l.startswith('ecm/')}

    # ---- teleoperation --------------------------------------------------------
    def reset_arms(self):
        commands = {}
        for arm in self.arms:
            arm.tip = np.array(HOME_TIPS[arm.index], float)
            arm.yaw = 0.
            arm.open = 0. if arm.instrument.jaw_locked else 1.
            arm.seed = [0., 0., .1 * SCALE, 0., 0., 0.]
            ik = arm.solve(arm.tip, arm.yaw)
            if not ik['success']:
                raise RuntimeError(f'Arm {arm.index + 1} home IK failed: {ik}')
            arm.seed = [ik['positions'][n] for n in ACTIVE]
            commands.update(arm.joint_commands(ik['positions'], arm.open))
        self.robot.reset_joint(commands)

    def move_arm(self, index, tip=None, yaw=None, open_fraction=None, offset=None):
        """Command an arm toward a tip target. Returns False (and keeps the previous target) when IK fails.

        `offset` displaces the commanded tip from the target (the compliance the user feels): the target stays
        where the operator put it while the instrument yields to what it is pushing against.
        """
        arm = self.arms[index]
        new_tip = arm.tip if tip is None else np.clip(np.asarray(tip, float), TIP_BOX[:, 0], TIP_BOX[:, 1])
        new_yaw = arm.yaw if yaw is None else float(np.clip(yaw, -1.2, 1.2))
        new_open = arm.open if open_fraction is None else float(np.clip(open_fraction, 0., 1.))
        shift = np.zeros(3) if offset is None else np.asarray(offset, float)
        command = np.clip(new_tip + shift, TIP_BOX[:, 0], TIP_BOX[:, 1])
        ik = arm.solve(command, new_yaw)
        arm.reachable = bool(ik['success'])
        if not arm.reachable:
            return False
        arm.tip, arm.yaw, arm.open, arm.offset = new_tip, new_yaw, new_open, shift
        arm.seed = [ik['positions'][n] for n in ACTIVE]
        self.robot.command(arm.joint_commands(ik['positions'], arm.open))
        return True

    def set_scope(self, q):
        """Scope joints (yaw, pitch_end, main_insertion, tool) in radians / scaled metres, clamped to limits."""
        if not self.ecm:
            return
        control = self.robot.control.joint_target_pos.numpy()
        for name, value in q.items():
            if name not in self.ecm:
                continue
            _, d, lo, hi = self.ecm[name]
            value = float(np.clip(value, lo, hi))
            self.scope_q[name] = value
            control[d] = value
        pitch = self.scope_q['pitch_end']
        for name, coef in ECM_FOLLOWERS.items():
            if name in self.ecm:
                control[self.ecm[name][1]] = coef * pitch
        self.robot.control.joint_target_pos.assign(control)

    def scope_camera(self):
        """Eye, target and up of the endoscope view from the current ECM pose (or the fixed overhead camera)."""
        spec = self.scope_spec
        if not spec.ecm_body:
            eye = np.array([WORK_CENTER[0], WORK_CENTER[1], TABLE_TOP + 1.6])
            return eye, np.array([WORK_CENTER[0], WORK_CENTER[1], TABLE_TOP]), np.array([1., 0., 0.]), spec.fov_deg
        poses = self.robot.state.body_q.numpy()
        end, tip = poses[self.ecm_bodies['ecm_end_link']], poses[self.ecm_bodies['ecm_tip_link']]
        eye = end[:3].astype(float)
        forward = tip[:3] - eye
        forward /= np.linalg.norm(forward)
        up = Rotation.from_quat(end[3:]).as_matrix()[:, 0]
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        if spec.tilt_deg:
            # Angled optics: tilt the view axis 30 degrees below the shaft axis (toward the table); rolling the scope sweeps the cone.
            t = np.deg2rad(spec.tilt_deg)
            forward = np.cos(t) * forward - np.sin(t) * up
            up = np.cross(right, forward)
        return eye, eye + forward * 1.0, up, spec.fov_deg

    # ---- stepping and readout -------------------------------------------------
    def step(self, ticks=1, substeps=1):
        for _ in range(ticks):
            self.robot.step(1 / 240, substeps=substeps)

    def body_names(self):
        return self._body_names

    def tip_pose(self, index):
        pose = self.robot.state.body_q.numpy()[self.robot.bodies[self.arms[index].prefix + '_tool_tip_link']]
        return pose[:3].astype(float), pose[3:].astype(float)

    def jaw_torque(self, index):
        """Peak jaw motor torque (N*m, capped at 2 by the source) over the last tick."""
        coords = self.robot.coordinates
        d = self.robot.builder.joint_qd_start[self.robot.joints[self.arms[index].prefix + '_tool_gripper1_joint']]
        return float(self.motor.last_force[d])

    def contacts(self, min_force=1e-3):
        """Rigid contacts from the last solver step, summed per body pair."""
        m, d = self.robot.solver.mj_model, self.robot.solver.mj_data
        out = {}
        f6 = np.zeros(6)
        for i in range(d.ncon):
            mujoco.mj_contactForce(m, d, i, f6)
            normal = float(f6[0])
            if normal < min_force:
                continue
            c = d.contact[i]
            a, b = (int(self._mj_body_map[m.geom_bodyid[g]]) for g in c.geom)
            key = (min(a, b), max(a, b))
            entry = out.setdefault(key, {'normal': 0., 'tangential': 0., 'point': np.zeros(3), 'dir': np.zeros(3), 'count': 0})
            entry['normal'] += normal
            entry['tangential'] += float(np.hypot(f6[1], f6[2]))
            entry['point'] += np.asarray(c.pos) * normal
            entry['dir'] += np.asarray(c.frame[:3]) * normal
            entry['count'] += 1
        rows = []
        for (a, b), e in out.items():
            point = e['point'] / e['normal']
            direction = e['dir'] / max(np.linalg.norm(e['dir']), 1e-12)
            rows.append({'a': self._label(a), 'b': self._label(b), 'normal': e['normal'], 'tangential': e['tangential'],
                         'point': point.tolist(), 'direction': direction.tolist(), 'points': e['count']})
        rows.sort(key=lambda r: -r['normal'])
        return rows

    def _label(self, body):
        return 'world' if body < 0 else self._body_names[body]

    def close(self):
        self.robot = None

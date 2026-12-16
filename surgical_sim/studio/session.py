"""Physics session: owns the scene, runs it in real time on a thread, and publishes frames for the browser."""
import threading
import time
import traceback

import numpy as np

from .catalog import ASSETS, MATERIALS, SCALE, SCOPES, TABLE_TOP, WORK_CENTER
from .export import pack, scene_geometry
from .rig import PlacedAsset, Rig, SceneSpec

FRAME_DT = 1 / 30.            # simulated seconds per published frame
RIGID_TICKS = 8               # 8 ticks of 1/240 s per frame
SUBFRAMES = 4                 # rigid/MPM interleaving per frame
MESH_EVERY = 2                # deformable surfaces every Nth frame
DOMAIN = .56
GRID = 112
COMMAND_TTL = .6              # seconds a held-key velocity survives without a refresh
GRIP_RATE = 2.5               # jaw opening fraction per second
ARM_SPEED = .45               # tip speed at full key deflection (sim m/s, 5x scaled world)
SMOOTH = .5
MAX_YIELD = .06             # largest compliance displacement (m)
YIELD_FILTER = .3


class StudioSession:
    def __init__(self, device='cuda:0'):
        self.device = device
        self.lock = threading.RLock()
        self.cond = threading.Condition()
        self.rig = None
        self.mpm = None
        self.bank = None
        self.spec = None
        # Unique per process, so a viewer left open across a server restart always reloads the scene.
        self.generation = int(time.time()) % 1_000_000 * 100
        self.status = 'idle'
        self.message = 'No scene built yet'
        self.scene_blob = b''
        self.frame_id = 0
        self.sim_time = 0.
        self.frame_blob = b''
        self.last_header = None
        self.paused = False
        self.options = {'speed': 1., 'two_way': True, 'compliance': .002, 'jaw_torque': .25, 'time_scale': 1.}
        self.inputs = {'arms': [], 'scope': np.zeros(4), 'stamp': 0.}
        self.pending_actions = []
        self.running = False
        self.thread = None
        self.stats = {'rt': 0., 'physics_ms': 0., 'mpm_ms': 0., 'mesh_ms': 0.}
        self._wrenches = {}
        self._net = np.zeros((2, 3))

    # ---- scene construction --------------------------------------------------
    def build(self, spec):
        """(Re)build the whole scene. Blocks until the first frame can be served."""
        with self.lock:
            self.status, self.message = 'building', 'Building scene...'
            self.running = False
        if self.thread is not None:
            self.thread.join(timeout=10)
        try:
            with self.lock:
                started = time.time()
                spec = spec.validate()
                rig = Rig(spec)
                mpm = self._build_mpm(rig, spec)
                bank = None
                from .colliders import ColliderBank
                bank = ColliderBank(rig)
                self.rig, self.mpm, self.bank, self.spec = rig, mpm, bank, spec
                self.generation += 1
                header, arrays = scene_geometry(rig.robot.model, rig.robot.builder)
                header.update(generation=self.generation, table_top=TABLE_TOP, work_center=list(WORK_CENTER),
                              arms=len(rig.arms), instrument=spec.instrument, scope=spec.scope,
                              tip_box=rig_tip_box(), colliders=bank.labels(),
                              deformables=[a.name for a in mpm.assets] if mpm else [],
                              deformable_info=[{'name': f'asset{n}_{a.key}', 'material': a.material}
                                               for n, a in enumerate(spec.assets) if a.material != 'rigid'],
                              scope_label=SCOPES[spec.scope].label,
                              rigid_assets=[{'label': a['label'], 'prefix': a['prefix']} for a in rig.rigid_assets])
                self.scene_blob = pack(header, arrays)
                self.inputs = {'arms': [dict(vel=np.zeros(4), set=None, open=None, yaw=None, stamp=0.) for _ in rig.arms],
                               'scope': np.zeros(4), 'stamp': 0.}
                self._wrenches = {}
                self.paused = False
                self.sim_time = 0.
                self._net = np.zeros((2, 3))
                rig.step(60)                              # let dropped assets settle
                self.message = f'Scene ready in {time.time() - started:.1f} s'
                self.status = 'running'
        except Exception as error:                      # surfaced to the UI, never crashes the server
            traceback.print_exc()
            with self.lock:
                self.status, self.message = 'error', f'{type(error).__name__}: {error}'
            raise
        self.running = True
        self.thread = threading.Thread(target=self._loop, name='studio-physics', daemon=True)
        self.thread.start()

    def _build_mpm(self, rig, spec):
        deformable = [(n, a) for n, a in enumerate(spec.assets) if a.material != 'rigid']
        if not deformable:
            return None
        from .deformable import StudioMPM
        from . import sampling
        dx = DOMAIN / GRID
        origin = np.array([WORK_CENTER[0] - DOMAIN / 2, WORK_CENTER[1] - DOMAIN / 2, TABLE_TOP - 6 * dx])
        mpm = StudioMPM(origin, n=GRID, size=DOMAIN, floor_z=TABLE_TOP, device=self.device)
        rng = np.random.RandomState(spec.seed)
        for n, placed in deformable:
            asset, material = ASSETS[placed.key], MATERIALS[placed.material]
            if asset.kind == 'mesh':
                cloud = sampling.mesh_points(asset.path, asset.source, asset.scale, mpm.spacing, rng)
            else:
                cloud = sampling.primitive_points(asset.kind, asset.size, mpm.spacing, rng)
            center = np.array([WORK_CENTER[0] + placed.x, WORK_CENTER[1] + placed.y])
            cloud = sampling.place(cloud, (0., 0.), TABLE_TOP, placed.yaw, .6 * mpm.dx)
            half = np.abs(cloud[:, :2]).max(axis=0)
            low, high = origin[:2] + 3.5 * dx + half, origin[:2] + (GRID - 3.5) * dx - half
            if np.any(low > high):
                raise ValueError(f'{asset.label} is larger than the {DOMAIN:.2f} m deformable domain')
            center = np.clip(center, low, high)
            pinned = np.zeros(len(cloud), bool)
            if placed.pin != 'none':
                reach = 2.2 * mpm.dx
                xmin, xmax = cloud[:, 0].min(), cloud[:, 0].max()
                pinned |= (cloud[:, 0] < xmin + reach) & (placed.pin in ('left', 'both'))
                pinned |= (cloud[:, 0] > xmax - reach) & (placed.pin in ('right', 'both'))
            cloud[:, :2] += center
            mpm.add_asset(f'asset{n}_{placed.key}', cloud, material, pinned=pinned)
        mpm.finalize()
        # Compile the kernels now (several seconds on first use) so the loop never stalls mid-teleop.
        from .colliders import ColliderBank
        mpm.set_colliders(ColliderBank(rig).snapshot())
        mpm.step(mpm.dt)
        mpm.surfaces()
        mpm.reset()
        return mpm

    # ---- input ------------------------------------------------------------------
    def submit(self, message):
        """Merge a browser message. Held velocities persist until refreshed or expired."""
        now = time.time()
        with self.lock:
            if self.rig is None:
                return
            for i, arm in enumerate(message.get('arms', [])):
                if i >= len(self.inputs['arms']) or arm is None:
                    continue
                slot = self.inputs['arms'][i]
                if 'vel' in arm:
                    vel = np.asarray(arm['vel'], float)
                    if vel.shape != (4,) or not np.isfinite(vel).all():
                        raise ValueError('vel must be four finite numbers')
                    slot['vel'] = np.clip(vel, -1, 1)
                    slot['stamp'] = now
                if 'set' in arm:
                    target = None if arm['set'] is None else np.asarray(arm['set'], float)
                    if target is not None and (target.shape != (3,) or not np.isfinite(target).all()):
                        raise ValueError('set must be three finite numbers or null')
                    slot['set'] = target
                if 'open' in arm:
                    slot['open'] = None if arm['open'] is None else float(np.clip(arm['open'], 0, 1))
                if 'yaw' in arm:
                    slot['yaw'] = None if arm['yaw'] is None else float(arm['yaw'])
            if 'scope' in message:
                scope = np.asarray(message['scope'], float)
                if scope.shape != (4,) or not np.isfinite(scope).all():
                    raise ValueError('scope must be four finite numbers')
                self.inputs['scope'] = np.clip(scope, -1, 1)
                self.inputs['stamp'] = now
            for action in message.get('actions', []):
                if action in ('pause', 'resume', 'toggle_pause', 'reset_arms', 'reset_tissue'):
                    self.pending_actions.append(action)

    def set_option(self, **kwargs):
        with self.lock:
            for key, value in kwargs.items():
                if key not in self.options:
                    raise KeyError(key)
                self.options[key] = value
            if self.rig is not None and 'jaw_torque' in kwargs:
                self.rig.motor.set_force_limit(None, kwargs['jaw_torque'])

    def _handle_actions(self):
        for action in self.pending_actions:
            if action == 'pause':
                self.paused = True
            elif action == 'resume':
                self.paused = False
            elif action == 'toggle_pause':
                self.paused = not self.paused
            elif action == 'reset_arms':
                self.rig.reset_arms()
            elif action == 'reset_tissue' and self.mpm is not None:
                self.mpm.reset()
        self.pending_actions = []

    def _apply_arm_inputs(self, dt):
        now = time.time()
        speed = ARM_SPEED * self.options['speed']
        for i, arm in enumerate(self.rig.arms):
            slot = self.inputs['arms'][i]
            vel = slot['vel'] if now - slot['stamp'] < COMMAND_TTL else np.zeros(4)
            tip = arm.tip + vel[:3] * speed * dt
            if slot['set'] is not None:                   # absolute target (mouse drag): bounded approach speed
                delta = slot['set'] - tip
                step = 2.5 * speed * dt
                norm = np.linalg.norm(delta)
                if norm <= step:
                    tip = slot['set']
                    if not slot.get('hold'):
                        slot['set'] = None
                else:
                    tip = tip + delta / norm * step
            yaw = arm.yaw + vel[3] * 1.2 * dt
            if slot.get('yaw') is not None:
                yaw = arm.yaw + float(np.clip(slot['yaw'] - arm.yaw, -1.5 * dt, 1.5 * dt))
            open_fraction = arm.open
            if slot['open'] is not None:
                open_fraction += np.clip(slot['open'] - open_fraction, -GRIP_RATE * dt, GRIP_RATE * dt)
            # Compliance: the instrument yields by force / stiffness (first-order filtered so the force-feedback
            # loop through the tissue stays stable). A newton of push-back moves the tip `compliance` metres.
            wanted = np.clip(self._net[i] * self.options['compliance'], -MAX_YIELD, MAX_YIELD)
            offset = arm.offset + YIELD_FILTER * (wanted - arm.offset)
            if (np.allclose(tip, arm.tip) and abs(yaw - arm.yaw) < 1e-9 and abs(open_fraction - arm.open) < 1e-9
                    and np.linalg.norm(offset - arm.offset) < 2e-5):
                continue
            self.rig.move_arm(i, tip=tip, yaw=yaw, open_fraction=open_fraction, offset=offset)
        if self.rig.ecm and now - self.inputs['stamp'] < COMMAND_TTL:
            v = self.inputs['scope']
            q = self.rig.scope_q
            self.rig.set_scope({'yaw': q['yaw'] + v[0] * .8 * dt, 'pitch_end': q['pitch_end'] + v[1] * .6 * dt,
                                'main_insertion': q['main_insertion'] + v[2] * .5 * dt, 'tool': q['tool'] + v[3] * 1.0 * dt})

    # ---- main loop ---------------------------------------------------------------
    def _loop(self):
        next_time = time.perf_counter()
        wall0, sim0, last_report = time.perf_counter(), 0., time.perf_counter()
        frames = 0
        try:
            while self.running:
                period = FRAME_DT / max(self.options['time_scale'], 1e-3)
                if self.paused:
                    with self.lock:
                        self._handle_actions()
                        self._publish(frames, [], [], mesh=False)
                    frames += 1
                    time.sleep(.05)
                    next_time = time.perf_counter()
                    continue
                t0 = time.perf_counter()
                with self.lock:
                    self._handle_actions()
                    self._apply_arm_inputs(FRAME_DT)
                    contacts, tissue = self._advance()
                    self.sim_time += FRAME_DT
                    t1 = time.perf_counter()
                    mesh = self.mpm is not None and frames % MESH_EVERY == 0
                    self._publish(frames, contacts, tissue, mesh=mesh)
                frames += 1
                done = time.perf_counter()
                self.stats['physics_ms'] = .9 * self.stats['physics_ms'] + .1 * (t1 - t0) * 1e3
                next_time += period
                lag = next_time - done
                if lag > 0:
                    time.sleep(lag)
                elif lag < -.5:
                    next_time = done                      # fell far behind: do not try to catch up
                if done - last_report > 1.:
                    self.stats['rt'] = (frames * FRAME_DT - sim0) / (done - wall0) if done > wall0 else 0.
                    wall0, sim0, last_report = done, frames * FRAME_DT, done
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                self.status, self.message = 'error', f'Physics stopped: {type(error).__name__}: {error}'
            self.running = False

    def _advance(self):
        """One published frame of simulation. Returns averaged rigid contacts and tissue forces."""
        rig, mpm, bank = self.rig, self.mpm, self.bank
        per_sub = RIGID_TICKS // SUBFRAMES
        sums, counts = {}, 0
        tissue_force = None
        mpm_time = 0.
        for sub in range(SUBFRAMES):
            if self._wrenches:
                rig.motor.set_external(self._wrenches)
            for _ in range(per_sub):
                rig.step(1)
                for c in rig.contacts():
                    key = (c['a'], c['b'])
                    e = sums.setdefault(key, {'normal': 0., 'tangential': 0., 'point': np.zeros(3), 'direction': np.zeros(3), 'peak': 0., 'n': 0})
                    e['normal'] += c['normal']
                    e['tangential'] += c['tangential']
                    e['point'] += np.array(c['point']) * c['normal']
                    e['direction'] += np.array(c['direction']) * c['normal']
                    e['peak'] = max(e['peak'], c['normal'])
                    e['n'] += 1
                counts += 1
            if mpm is not None:
                t = time.perf_counter()
                snapshot = bank.snapshot()
                mpm.set_colliders(snapshot)
                mpm.step(FRAME_DT / SUBFRAMES)
                mpm_time += time.perf_counter() - t
        contacts = []
        for (a, b), e in sums.items():
            weight = max(e['normal'], 1e-12)
            contacts.append({'a': a, 'b': b, 'normal': e['normal'] / counts, 'peak': e['peak'], 'tangential': e['tangential'] / counts,
                             'point': (e['point'] / weight).tolist(), 'direction': (e['direction'] / max(np.linalg.norm(e['direction']), 1e-12)).tolist()})
        contacts.sort(key=lambda c: -c['normal'])
        tissue = []
        if mpm is not None:
            forces = mpm.pop_forces()
            self.stats['mpm_ms'] = .9 * self.stats['mpm_ms'] + .1 * mpm_time * 1e3
            for n, d in enumerate(bank.defs):
                f = forces['force'][n]
                magnitude = float(np.linalg.norm(f))
                if magnitude > 1e-3 and forces['nodes'][n] > 0:
                    tissue.append({'collider': d.label, 'force': f.tolist(), 'magnitude': magnitude,
                                   'point': forces['point'][n].tolist(), 'nodes': int(forces['nodes'][n])})
            tissue.sort(key=lambda t: -t['magnitude'])
            if self.options['two_way']:
                self._wrenches = bank.wrenches(forces, SMOOTH, self._wrenches)
            else:
                self._wrenches = {}
                rig.motor.set_external({})
        return contacts[:16], tissue[:16]

    # ---- publishing ----------------------------------------------------------------
    def _publish(self, frame, contacts, tissue, mesh):
        rig = self.rig
        poses = rig.robot.state.body_q.numpy().astype(np.float32)
        eye, target, up, fov = rig.scope_camera()
        tools = []
        for i, arm in enumerate(rig.arms):
            tip, _ = rig.tip_pose(i)
            tool_force = sum(c['normal'] for c in contacts if arm_label(i) in c['a'] + c['b'])
            contact_vectors = [np.asarray(t['force']) for t in tissue if t['collider'].startswith(arm_label(i))]
            # Net force the tissue exerts on the instrument; the opposing pinch forces on the two blades cancel.
            net = np.sum(contact_vectors, axis=0) if contact_vectors else np.zeros(3)
            pinch = sum(t['magnitude'] for t in tissue if t['collider'].startswith(arm_label(i))) / 2
            tool_tissue = float(np.linalg.norm(net))
            self._net[i] = net
            tools.append({'index': i, 'tip': tip.tolist(), 'target': arm.tip.tolist(), 'yaw': arm.yaw, 'open': arm.open,
                          'lag': float(np.linalg.norm(np.asarray(tip) - arm.tip)), 'reachable': arm.reachable,
                          'jaw_torque': rig.jaw_torque(i), 'rigid_force': float(tool_force), 'tissue_force': float(tool_tissue),
                          'pinch': float(pinch), 'tissue_vector': net.tolist()})
        arrays, meshes, stats = [poses], [], []
        if self.mpm is not None:
            if mesh:
                t = time.perf_counter()
                surfaces = self.mpm.surfaces()
                self.stats['mesh_ms'] = .9 * self.stats['mesh_ms'] + .1 * (time.perf_counter() - t) * 1e3
                for s in surfaces:
                    stats.append(s['stats'])
                    if len(s['vertices']):
                        meshes.append({'name': s['name'], 'vertices': len(s['vertices']), 'faces': len(s['faces'])})
                        arrays += [s['vertices'], s['faces'].reshape(-1), s['normals'], s['strain'], s['torn'], s['fixed']]
                    else:
                        meshes.append({'name': s['name'], 'vertices': 0, 'faces': 0})
                self._last_stats = stats
            else:
                stats = getattr(self, '_last_stats', [])
        header = {'frame': frame, 'generation': self.generation, 'time': self.sim_time,
                  'status': self.status, 'paused': self.paused, 'meshes': meshes if mesh else None, 'tools': tools,
                  'contacts': contacts, 'tissue': tissue, 'assets': stats,
                  'scope': {'eye': eye.tolist(), 'target': np.asarray(target).tolist(), 'up': np.asarray(up).tolist(), 'fov': fov},
                  'timing': dict(self.stats), 'options': dict(self.options)}
        self.last_header = header
        blob = pack(header, arrays)
        with self.cond:
            self.frame_blob = blob
            self.frame_id += 1
            self.cond.notify_all()

    def status_dict(self):
        return {'status': self.status, 'message': self.message, 'generation': self.generation, 'paused': self.paused,
                'timing': dict(self.stats)}

    def wait_frame(self, since, timeout=.2):
        with self.cond:
            if self.frame_id <= since:
                self.cond.wait(timeout)
            return self.frame_id, self.frame_blob

    def shutdown(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=5)


def arm_label(index):
    return ('psm/', 'psm2/')[index]


def rig_tip_box():
    from .rig import TIP_BOX
    return TIP_BOX.tolist()

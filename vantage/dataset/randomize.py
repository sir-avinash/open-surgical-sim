"""Per-rollout randomization draws and their application.

All draws come from a SEPARATE RNG stream (`np.random.default_rng([RAND_SALT, seed, draw_id])`), never from `env.rng`,
so the validated task seeds keep their meaning (object / target placement is the task's own seeded sampler; its realised values are logged).
The realised draw is stored in the episode metadata and can be replayed with `draw_from_json`.
"""
import numpy as np
from . import config as C

RAND_SALT = 0x5eed7a


def _logu(rng, lo_hi):
    return float(np.exp(rng.uniform(np.log(lo_hi[0]), np.log(lo_hi[1]))))


def cct_to_rgb(kelvin):
    """Tanner Helland approximation of blackbody colour, normalised so the largest channel is 1."""
    t = kelvin / 100.
    r = 255. if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255. if t >= 66 else (0. if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307)
    rgb = np.clip(np.array([r, g, b]) / 255., 0, 1)
    return (rgb / rgb.max()).tolist()


def draw(task, seed, draw_id=0):
    """One randomization draw (JSON-serialisable)."""
    rng = np.random.default_rng([RAND_SALT, int(seed), int(draw_id), C.TASK_ID[task]])
    d = {'task': task, 'seed': int(seed), 'draw_id': int(draw_id)}
    ph = {}
    if task == 'grape':
        ph['stiff_scale'] = _logu(rng, C.GRAPE_STIFF_SCALE)
        ph['damp_scale'] = _logu(rng, C.GRAPE_DAMP_SCALE)
        ph['friction_scale'] = 1.0   # grape contact friction is a numerical choice of the VBD coupling (SOFT_CONTACT), not randomised
        ph['mass_scale'] = 1.0
    else:
        ph['friction_scale'] = _logu(rng, C.FRICTION_SCALE)
        ph['mass_scale'] = float(rng.uniform(*C.MASS_SCALE))
        if task == 'rings':   # the rings oracle failed at needle mass x0.9, x1.05 and x1.122 on seed 0 (nominal and friction x1.025 passed) -> mass is not randomised
            ph['mass_scale'] = 1.0
    d['physics'] = ph
    n = C.N_TOOLS[task]
    pre = rng.uniform(-C.PREROLL_XYZ, C.PREROLL_XYZ, size=(C.PREROLL_ACTIONS, n, 3))
    d['tool_start'] = {'preroll_xyz_action_units': pre.tolist(), 'jaw_cmd': C.PREROLL_JAW}
    az, el = rng.uniform(*C.KEY_AZ), rng.uniform(*C.KEY_EL)
    kind = C.SURFACE_KINDS[int(rng.integers(len(C.SURFACE_KINDS)))]
    cct = float(rng.uniform(*C.KEY_CCT))
    d['light'] = {'key_azimuth_deg': float(az), 'key_elevation_deg': float(el), 'key_intensity_scale': _logu(rng, C.KEY_INTENSITY_SCALE),
                  'key_cct_K': cct, 'key_rgb': cct_to_rgb(cct)}
    d['appearance'] = {'surface_kind': kind, 'surface_seed': int(rng.integers(1 << 30)),
                       'obj_hue': float(rng.uniform(*C.OBJ_HUE)), 'obj_sat': float(rng.uniform(*C.OBJ_SAT)),
                       'obj_value_gain': float(rng.uniform(0.85, 1.15)),
                       'texture': ['none', 'checker', 'noise'][int(rng.integers(3))], 'texture_scale': float(rng.uniform(0.5, 2.0)),
                       'texture_strength': float(rng.uniform(0.15, 0.5)), 'grape_hue_shift': float(rng.uniform(-0.05, 0.05))}
    d['noise_seed'] = int(rng.integers(1 << 30))
    d['camera_seed'] = int(rng.integers(1 << 30))
    return d


def dome_scale(wave_seed):
    rng = np.random.default_rng([RAND_SALT, 99, int(wave_seed)])
    return _logu(rng, C.DOME_SCALE)


# ---------------------------------------------------------------- physics application (rigid: through the compiled MuJoCo model)
def apply_rigid_physics(te, ph, object_newton_bodies):
    """Scale all geom sliding friction and the manipulated objects' mass+inertia in the compiled CPU MuJoCo model; read the values back.

    The rigid tasks' contact solver (CoupledContactMotor) uses `mu = min(10, product of the two geoms' sliding friction)`, so scaling every geom by s scales the pair
    friction by s**2. Every geom is therefore scaled by sqrt(scale): the effective pair friction is then `scale` (0.7 to 1.4), the registered range.
    Returns a record with the realised values read FROM the solver (geom ratio and the implied pair ratio)."""
    import mujoco
    sol = te.robot.solver
    m, dd = sol.mj_model, sol.mj_data
    f0 = m.geom_friction[:, 0].copy()
    geom_scale = float(np.sqrt(ph['friction_scale']))
    m.geom_friction[:, 0] = f0 * geom_scale
    mapping = sol.mjc_body_to_newton.numpy()[0]
    nat = [int(b) for b in range(m.nbody) if int(mapping[b]) in set(int(x) for x in object_newton_bodies)]
    before = [float(m.body_mass[b]) for b in nat]
    for b in nat:
        m.body_mass[b] *= ph['mass_scale']
        m.body_inertia[b] *= ph['mass_scale']
    if nat:   # constants (subtree mass, inv-weights) depend on the masses; qpos/qvel/act are restored (mj_setConst resets the data's pose)
        keep = (dd.qpos.copy(), dd.qvel.copy(), dd.qacc_warmstart.copy(), dd.time)
        mujoco.mj_setConst(m, dd)
        dd.qpos[:], dd.qvel[:], dd.qacc_warmstart[:], dd.time = keep
        mujoco.mj_forward(m, dd)
    return {'friction_scale_applied': float(ph['friction_scale']), 'geom_friction_scale_applied': geom_scale, 'pair_friction_semantics': 'product', 'geom_friction_mean_before': float(f0.mean()),
            'geom_friction_mean_after': float(m.geom_friction[:, 0].mean()), 'object_native_bodies': nat,
            'object_mass_before': before, 'object_mass_after': [float(m.body_mass[b]) for b in nat],
            'mass_scale_applied': float(ph['mass_scale'])}


def object_bodies_of(task, te):
    if task in ('peg', 'bipeg', 'needlepick', 'regrasp'):
        return list(te.needle_bodies.values())
    if task == 'pickplace':
        return [b for d in te.object_bodies for b in d.values()]
    if task == 'rings':
        return list(te.source_bodies[13].values())
    return []


def grape_overrides(ph):
    """Constructor kwargs for GrapePeel (class dict attributes are copied and scaled, the class itself is not modified)."""
    from vantage.tasks.grape_peel import GrapePeel
    g = dict(GrapePeel.GRAPE); f = dict(GrapePeel.FLAP)
    g['k_mu'] *= ph['stiff_scale']; g['k_lambda'] *= ph['stiff_scale']; g['k_damp'] *= ph['damp_scale']
    f['tri_ke'] *= ph['stiff_scale']; f['tri_ka'] *= ph['stiff_scale']; f['tri_kd'] *= ph['damp_scale']
    return {'GRAPE': g, 'FLAP': f, 'FRAME_EVERY': C.TICKS_PER_FRAME}

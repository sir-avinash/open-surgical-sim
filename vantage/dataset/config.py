"""Ranges and constants of the viewpoint-variation dataset (see vantage/docs/dataset.md).

The ranges are drawn per episode by `randomize.draw`; the validation thresholds at the end are the ones `python -m vantage validate` reports against.
"""
import os
import tempfile

import numpy as np


def data_root():
    """Directory the command-line tools read and write datasets under: $VANTAGE_DATA_ROOT, default ./data."""
    return os.environ.get('VANTAGE_DATA_ROOT') or os.path.join('.', 'data')


def data_path(*parts):
    return os.path.join(data_root(), *parts)


def scratch_dir():
    return tempfile.gettempdir()


TASKS = ['peg', 'bipeg', 'needlepick', 'regrasp', 'pickplace', 'rings', 'grape']
TASK_NAMES = {'peg': 'PegTransfer', 'bipeg': 'BiPegTransferFar', 'needlepick': 'NeedlePickCentre', 'regrasp': 'NeedleRegraspBluntTipUp',
              'pickplace': 'PickAndPlace', 'rings': 'NeedleRingsRegraspV3', 'grape': 'GrapePeel'}
TASK_ID = {t: i for i, t in enumerate(TASKS)}
N_TOOLS = {'peg': 1, 'bipeg': 2, 'needlepick': 1, 'regrasp': 2, 'pickplace': 1, 'rings': 2, 'grape': 2}
ACTION_DIM = {'peg': 5, 'bipeg': 10, 'needlepick': 5, 'regrasp': 10, 'pickplace': 5, 'rings': 10, 'grape': 10}
ORACLE = {'peg': 'GentlePegOracle', 'bipeg': 'GentleBiPegOracle', 'needlepick': 'NeedlePickCentre.get_oracle_action',
          'regrasp': 'stock NeedleRegraspBluntTipUp oracle (tasks.oracle.oracle_action)', 'pickplace': 'GentlePickAndPlaceOracle',
          'rings': 'NeedleRingsRegraspV3Oracle', 'grape': 'GrapePeelOracle'}
# What holds or moves the objects, per task (never empty; see vantage/docs/oracles-and-validation.md).
CAUSALITY = {
    'peg': 'WELD_ASSISTED(strict gated BoundedWeld cap 10; both jaws touch before it forms)',
    'bipeg': 'WELD_ASSISTED(strict gated BoundedWeld cap 10, form_dwell 3; giver/receiver welds; one-jaw holds on part of the ticks)',
    'needlepick': 'WELD_ASSISTED(BoundedWeld cap 20 formed in jaw contact)',
    'regrasp': 'WELD_ASSISTED(BoundedWeld cap 20; reset weld + WorldTarget pin at reset only)',
    'pickplace': 'WELD_ASSISTED(strict gated BoundedWeld cap 10 per object)',
    'rings': 'WELD_ASSISTED(two simultaneous welds at handover, cap 20, kept up to 3 steps after contact loss)',
    'grape': 'HIDDEN_ACTUATOR_BY_RULE(scripted seam release + per-substep anchor snaps + uncapped 8-particle tab pin; audit rating)',
}
# --- oracle harness options (off by default: the validated oracles run unchanged; `tasks.parse_fixes`)
PICKPLACE_LIFT_VZ = 0.3         # vertical command during the pick-and-place lift (validated default 0.6)
NEEDLEPICK_LIFT_CMD = 0.3       # vertical command of a FLAT-needle lift until the weld exists (validated: full speed)
GRAPE_VBD_ITERS = 16            # VBD iterations per tick (validated 8); numerical option `gp_vbd`
GRAPE_TEAR_CATCHUP = 0.008      # scene units; option `gp_tear`
BIPEG_OPEN_STEP = 0.005         # option `bp_slowopen`: giver jaw opening ramp step (validated .02)
BIPEG_STALL_YAW_DEG = 0.2       # option `bp_stall`: yaw change over 3 actions below which a position-reached waypoint is accepted
# --- viewpoint / appearance rules (each is a rejection or push-back rule applied while sampling, not a validation threshold)
NEEDLE_WIRE_SIM = 0.005          # needle wire thickness (1.0 mm real, mesh z extent) in sim units
NEEDLE_MIN_PX = 1.2              # minimum projected needle wire width (px) at the median camera-to-needle depth (measured medians without the rule: needle pick 1.51, regrasp 1.06, rings 1.59 px)
CONTRAST_MIN_RATIO = 2.0         # albedo luminance ratio (Y+0.01) object vs table; or hue difference >= CONTRAST_MIN_HUE_DEG for saturated pairs
CONTRAST_MIN_HUE_DEG = 40.
EXPOSURE_MIN_CARD = 0.30         # 95th percentile of the linear luminance on a diffuse reference card (albedo 0.5, floating 0.5 sim above the work centre, visible only in the probe render) in frame 0, median over the cameras that see it; section 8.6
CONTRAST_MAX_TRIES = 8
EXPOSURE_MAX_TRIES = 8
# --- validation-only marker renders (`generate --markers`): every `marker_stride(T)`-th frame, enough of them for the per-camera checks of `validate-geometry`
MARKER_STRIDE_MAX = 5           # the stride of long episodes
MARKER_MIN_FRAMES = 20          # marker frames a shorter episode should still give (4 times G1_MIN_MATCHES: occlusion and the match gate drop some)
G1_MIN_MATCHES = 5              # unoccluded marker matches a camera needs before its reprojection error is judged (G1)


def marker_stride(n_frames):
    """Frame stride of the marker render of an episode with `n_frames` frames: 5 for episodes of 100 frames or more, smaller for short ones so that
    at least about MARKER_MIN_FRAMES marker frames exist (stride 1 below 40 frames)."""
    return max(1, min(MARKER_STRIDE_MAX, int(n_frames) // MARKER_MIN_FRAMES))


# --- timing
TICKS_PER_FRAME = 24            # 240 Hz physics -> 10 Hz frames
FRAME_DT = 0.1
IMG = 256

# --- physical randomization (per rollout; drawn from a separate RNG stream, never env.rng)
FRICTION_SCALE = (0.7, 1.4)     # log-uniform, applied to every geom's sliding friction. The rigid tasks' contact solver multiplies the two geoms' values, so the
                                # effective pair friction is scale**2 (0.49-1.96 for this range); apply sqrt(scale) per geom to get the nominal 0.7-1.4 effective range
MASS_SCALE = (0.8, 1.25)        # uniform, mass and inertia of the manipulated objects (needle / block / pick objects); rigid tasks only
GRAPE_STIFF_SCALE = (0.7, 1.4)  # log-uniform on k_mu = k_lambda (600) and on flap tri_ke = tri_ka (200)
GRAPE_DAMP_SCALE = (0.5, 2.0)   # log-uniform on k_damp (1e-3) and tri_kd (1e-3)
# --- tool start (pre-roll before frame 0: n physically actuated actions through the env's own controller)
PREROLL_ACTIONS = 2
PREROLL_XYZ = 0.4               # action units (1 unit = 0.01 * scale sim = 10 mm real): each axis U(-0.4, 0.4) per pre-roll action -> up to 8 mm real per axis
PREROLL_JAW = 0.5               # jaw command held open
# --- visual randomization
SURFACE_KINDS = ['black', 'black', 'gray', 'teal', 'navy']        # presentation.SURFACES via sample_surface (existing opt-in)
KEY_AZ = (0., 360.)             # deg
KEY_EL = (35., 80.)             # deg above the horizon
KEY_INTENSITY_SCALE = (0.6, 1.6)  # log-uniform multiplier on the reference key-light power
KEY_CCT = (3500., 7500.)        # kelvin
DOME_SCALE = (0.5, 1.5)         # log-uniform; ONE value per wave (the dome is stage-global)
OBJ_HUE = (0., 1.)              # pale task objects (piece / peg / tray / board) get a random hue; sat U(.25,.8); luminance kept
OBJ_SAT = (0.25, 0.8)
# --- cameras (per camera stream; fixed within an episode)
K_CAMERAS = 10
CAM_AZ_REL = (-60., 60.)        # deg from the task's reference azimuth
CAM_EL = (30., 70.)             # deg
CAM_VFOV = (35., 60.)           # deg
CAM_DIST_BACKOFF = (1.0, 1.3)   # multiplier on the closest distance that keeps the whole episode path inside the frame
FIT_MARGIN = 0.12               # NDC margin (fraction of half frame) kept free at the closest distance
CAM_BACKOFF_MAX = 2.4           # back-off may be extended beyond CAM_DIST_BACKOFF only to clear the robot links
CAM_ROBOT_CLEARANCE = 0.5       # sim units (100 mm real): the camera eye keeps this far from every sampled point of the PSM kinematic chains on all frames
MIN_BOX_FRAC = 0.04             # tracked-point bbox (tools + objects over the episode) fraction of the image area, at the selected distance
MAX_NDC_EDGE = 0.97             # every tracked point must satisfy |ndc| < this on every frame (hard accept)
# held-out camera set in normalised descriptor space (az_rel, el, vfov, backoff) -> [0,1]^4, farthest-point selected before generation
HELDOUT_N = 6
HELDOUT_SLOTS = 2             # the last 2 camera slots of every episode draw from the held-out set
HELDOUT_RADIUS = 0.12
CAND_POOL = 400
HELDOUT_SEED = 20261117
EPISODES_PER_TASK = 12
SPLIT = [0] * 8 + [1] * 2 + [2] * 2      # episode i -> train/val/test (episodes and their randomization draws are split together)

THRESHOLDS = dict(
    # 1 geometry
    tip_reproj_median_px=1.0, tip_reproj_p95_px=2.5, cam_label_float_tol=1e-9, cam_fixed_tol=0.0,
    # 2 cross-view
    xview_world_tol=0.0, xview_success_equal=True, triangulation_median_mm=3.0,
    # 3 coverage
    tool_in_frame_frac=0.95, box_frac_min=MIN_BOX_FRAC, az_spread_deg_min=60., el_spread_deg_min=20., fov_spread_deg_min=10.,
    # 4 randomization
    rand_range_tol=1e-9, rand_axis_coverage_min=0.6, determinism_pos_tol_mm=5.0, determinism_action_equal_frac=0.9,
    # 5 oracle success
    oracle_success_min=0.90,
    # 7 plumbing
    fps=10.0, fps_tol=1e-6,
)


def split_of(ep):
    return SPLIT[ep % len(SPLIT)]

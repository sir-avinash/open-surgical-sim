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
NEEDLEPICK_LIFT_CMD = 0.3       # vertical command of a FLAT-needle lift until the weld exists (validated: full speed). 0.15 was tried in a friction sweep and also stopped an IK solve on one seed, so it is not used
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
CONTRAST_MAX_TRIES = 8         # bound on appearance redraws (pixel contrast probe; deterministic from the seed)
# --- pixel contrast rule (V2): measured on rendered pixels against the object's actual neighbours
PIX_DELTA_E = 15.               # CIELAB (D65, CIE76) distance between the mean colours of the object and of a neighbour group ...
PIX_LUM_RATIO = 1.5             # ... or ratio of (linear luminance + 0.01) of the two; a neighbour group passes with either
PIX_MIN_OBJ_PX = 20             # an object is measured in a frame when its mask has at least this many pixels
PIX_RING_PX = 4                 # neighbour ring width (pixels), starting 1 px outside the mask (anti-aliased edge excluded); tool pixels (id 1) are not neighbours
PIX_THIN_CORE_FRAC = 0.25       # an object whose mask keeps less than this fraction of its pixels after a 1 px erosion is a wire (the needle): its colour is that of its core pixels
PIX_GROUP_MIN_FRAC = 0.10       # a neighbour id counts when it holds at least this fraction of the ring pixels (and 10 pixels)
PIX_PROBE_PASS = 0.95           # generation-time probe: every critical object must pass in this fraction of its visible samples (the V2 check requires 0.90)
PIX_PROBE_FRAMES = 4            # probe frames per episode (evenly spaced)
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
FRICTION_SCALE = (0.7, 1.4)     # log-uniform scale of the EFFECTIVE pair friction. The rigid tasks' contact solver multiplies the two geoms' values, so every geom is
                                # scaled by sqrt(scale) and the pair friction spans the registered range (scaling every geom by the scale itself would act as scale**2)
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
# Camera sampling region (descriptor: azimuth relative to the task's reference view, elevation, vertical fov, back-off). The region was chosen from the
# offline feasibility maps of `scripts/camera_feasibility.py` (see vantage/docs/dataset.md); `CAM_RANGES_TASK` overrides single entries per task.
CAM_RANGES = dict(az=(-90., 90.), el=(20., 75.), fov=(28., 68.), backoff=(1.0, 1.4))
CAM_RANGES_TASK = {          # per-task windows (offline feasibility maps, vantage/docs/dataset.md): the symmetric default leaves too little admissible region for these two
    'needlepick': dict(az=(30., 210.)),     # admissible fraction of the grid 0.94 in this window, 0.50 in the symmetric one (arm links and the RCM spheres sit on the reference side)
    'regrasp': dict(az=(90., 270.)),        # 0.88 against 0.16: the arms occupy the half of the circle around the reference view
    'rings': dict(el=(20., 65.)),           # 0.15 at 75 degrees elevation, 0.31 at 65 (six rings, two arms and the RCM spheres around the work area)
    'pickplace': dict(el=(20., 65.)),       # the admissible fraction falls to 0.21 at 75 degrees elevation (eye clearance from the instrument arms)
}
CAM_AZ_REL, CAM_EL, CAM_VFOV, CAM_DIST_BACKOFF = (CAM_RANGES[k] for k in ('az', 'el', 'fov', 'backoff'))     # the default region
STRATA_TRIES = 30               # training slots draw from their own azimuth / elevation / fov stratum for this many tries, then from the whole region
MIN_CAM_UNIT_DIST = 0.12        # cameras of one episode differ by at least this in the normalised descriptor space ...
MIN_CAM_FOV_DEG = 0.5           # ... and by at least this in vertical fov (no two cameras of an episode share intrinsics)
RINGS_TARGET_RING = 'random'    # NeedleRings target ring: seeded choice among the six rings (known limit: the handover and end pose are the same for every target)
# target-ring randomization (NeedleRings): every episode draws its target ring (`target_ring='random'`); the cameras frame all six rings
TARGET_RING_MIN_DISTINCT = 4    # check T1: distinct target rings among the NeedleRings episodes of a dataset of 8 or more episodes (6 rings exist)
BALL_CLEAR = 0.05               # sim units (10 mm real): the eye->ball line keeps this far from every sampled arm-chain point (occlusion proxy)
BALL_GEOM_MIN = 0.90            # fraction of sampled frames in which the ball is in frame and not occluded by the chain proxy (camera acceptance)
BALL_VISIBLE_MIN = 0.85         # check V3 (rendered pixels): fraction of marker-pass frames with the ball visible (below), in every camera
RINGS_BALL_ID = 3               # source id of the red target ball in NeedleRings
BALL_RADIUS_SIM = 0.015         # the rendered target ball (sphere.urdf radius 0.003 x scale 5)
BALL_PIX_FRAC = 0.5             # a frame counts when the ball's mask has at least this fraction of its projected disc area (and BALL_MIN_PX pixels)
BALL_MIN_PX = 8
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
    tool_in_frame_frac=0.95, box_frac_min=MIN_BOX_FRAC, az_spread_deg_min=120., el_spread_deg_min=30., fov_spread_deg_min=25.,
    # 4 randomization
    rand_range_tol=1e-9, rand_axis_coverage_min=0.6, determinism_pos_tol_mm=5.0, determinism_action_equal_frac=0.9,
    # 5 oracle success
    oracle_success_min=0.90,
    # 7 plumbing
    fps=10.0, fps_tol=1e-6,
)


def split_of(ep):
    return SPLIT[ep % len(SPLIT)]

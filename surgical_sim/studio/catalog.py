"""Selectable instruments, scopes, assets and material presets (pure data, no simulator imports)."""
from dataclasses import dataclass, field

# World coordinates follow the repository's SurRoL convention: metres at 5x scale, z up.
SCALE = 5.
TABLE_TOP = 3.38
WORK_CENTER = (2.75, 0.0)


@dataclass(frozen=True)
class Instrument:
    key: str
    label: str
    urdf: str
    source: str = 'main'
    jaw_locked: bool = False
    description: str = ''


INSTRUMENTS = {i.key: i for i in (
    Instrument('needle_driver', 'dVRK PSM - Large Needle Driver', 'psm/psm.urdf',
               description='SurRoL source PSM with articulated jaws; grip torque is capped at 2 N*m as in the source.'),
    Instrument('probe', 'dVRK PSM - Palpation probe (jaws locked closed)', 'psm/psm.urdf', jaw_locked=True,
               description='Same arm with the jaws held closed, giving a blunt tip for pressing, dragging and shearing.'),
)}


@dataclass(frozen=True)
class Scope:
    key: str
    label: str
    fov_deg: float
    tilt_deg: float = 0.
    ecm_body: bool = True
    description: str = ''


SCOPES = {s.key: s for s in (
    Scope('ecm_0', 'ECM endoscope - 0 deg, 60 deg FoV (SurRoL)', 60., 0.,
          description='Source ECM arm; the inset view follows its joint state.'),
    Scope('ecm_30', 'ECM endoscope - 30 deg angled, 60 deg FoV', 60., 30.,
          description='Angled optics: the view axis is tilted 30 deg off the shaft, as in a 30 deg laparoscope.'),
    Scope('ecm_wide', 'ECM endoscope - wide, 90 deg FoV', 90., 0.),
    Scope('overhead', 'Overhead fixed camera (no ECM arm)', 70., 0., ecm_body=False,
          description='Static camera above the table with no scope arm in the scene.'),
)}


@dataclass(frozen=True)
class Material:
    key: str
    label: str
    young: float = 0.            # Pa-like (sim units); 0 means rigid
    poisson: float = .3
    yield_stretch: float = 0.    # 0 disables plasticity; otherwise principal-stretch clamp (1 +/- value)
    tear_stretch: float = 0.     # 0 disables tearing; otherwise damage when max principal stretch exceeds it
    friction: float = .6
    damping: float = 0.          # viscous velocity damping rate (1/s); soft tissue is strongly damped
    description: str = ''


MATERIALS = {m.key: m for m in (
    Material('rigid', 'Rigid body', description='Newton rigid body with contact friction; graspable, pushable.'),
    Material('gel', 'Soft elastic gel', young=6000., poisson=.35, friction=.5, damping=5.,
             description='Very soft silicone gel: large elastic bending and shear, fully recovers.'),
    Material('tissue', 'Soft tissue (liver-like)', young=25000., poisson=.3, friction=.7, damping=7.,
             description='Elastic soft tissue: deforms and recovers; does not tear.'),
    Material('rubber', 'Firm rubber', young=35000., poisson=.3, friction=.9, damping=2.,
             description='Stiffer elastic solid.'),
    Material('dough', 'Plastic dough (permanent bend)', young=20000., poisson=.3, yield_stretch=.12, friction=.8, damping=10.,
             description='Yields past about 12% stretch, so bends and shears stay after release.'),
    Material('membrane', 'Tearable tissue', young=25000., poisson=.3, tear_stretch=1.45, friction=.7, damping=7.,
             description='Elastic until local stretch exceeds about 1.45, then the material fails and a tear opens.'),
)}


@dataclass(frozen=True)
class Asset:
    key: str
    label: str
    kind: str                       # 'urdf', 'block', 'sheet', 'strip', 'sphere', 'cylinder', 'mesh'
    path: str = ''
    source: str = 'dev'
    scale: float = SCALE
    size: tuple = ()                # full extents in metres (primitives)
    deformable: bool = False
    fixed: bool = False
    default_material: str = 'rigid'
    note: str = ''


ASSETS = {a.key: a for a in (
    Asset('soft_block', 'Block (14 x 14 x 4.5 cm)', 'block', size=(.14, .14, .045), deformable=True, default_material='tissue'),
    Asset('tissue_sheet', 'Tissue sheet (20 x 14 x 2.5 cm)', 'sheet', size=(.20, .14, .025), deformable=True, default_material='membrane'),
    Asset('tear_strip', 'Tear-test strip (30 x 2.2 x 2 cm)', 'strip', size=(.30, .022, .02), deformable=True, default_material='membrane'),
    Asset('soft_sphere', 'Sphere (12 cm)', 'sphere', size=(.12,), deformable=True, default_material='gel'),
    Asset('soft_cylinder', 'Cylinder (6 cm x 18 cm, lying)', 'cylinder', size=(.06, .18), deformable=True, default_material='tissue'),
    Asset('organ', 'Organ model (reserve_s1 mesh)', 'mesh', path='tissues/reserve_s1.urdf', deformable=True,
          scale=.22, default_material='tissue', note='Mesh voxelised into particles when deformable.'),
    Asset('needle', 'Suture needle (40 mm)', 'urdf', path='needle/needle_40mm_RL.urdf'),
    Asset('block_mesh', 'Wooden block', 'urdf', path='block/block.urdf'),
    Asset('gauze', 'Gauze', 'urdf', path='gauze/gauze.urdf'),
    Asset('pot', 'Pot', 'urdf', path='pot/pot.urdf'),
    Asset('ring', 'Ring', 'urdf', path='ring/ring.urdf'),
    Asset('cube', 'Cube', 'urdf', path='cube/cube.urdf'),
    Asset('tray_pad', 'Suture pad tray (fixed)', 'urdf', path='tray/tray_pad.urdf', fixed=True),
)}

SLOTS = 6
ROW_SPACING = .22

# Preset scenes: lists of (asset key, material key, x offset, y offset) relative to the work centre.
# Entries are (asset, material, x, y[, pin]); pin anchors the 'left', 'right' or 'both' ends of a deformable.
SCENES = {
    'Tissue palpation and tearing': [('soft_block', 'tissue', -.12, -.12), ('tissue_sheet', 'membrane', .1, -.12),
                                     ('tear_strip', 'membrane', -.02, .14, 'left')],
    'Tensile tear test (strip pinned at one end)': [('tear_strip', 'membrane', 0, 0, 'left')],
    'Material comparison (gel / tissue / rubber / dough)': [('soft_cylinder', 'gel', -.02, -.15), ('soft_cylinder', 'tissue', -.02, -.05),
                                                         ('soft_cylinder', 'rubber', -.02, .05), ('soft_cylinder', 'dough', -.02, .15)],
    'Rigid pick-and-place': [('tray_pad', 'rigid', 0, 0), ('needle', 'rigid', .02, .02), ('block_mesh', 'rigid', .1, -.12),
                             ('gauze', 'rigid', -.1, .1)],
    'Grasp soft tissue': [('tissue_sheet', 'tissue', 0, 0), ('needle', 'rigid', .15, .2)],
    'Empty table': [],
}
DEFAULT_SCENE = 'Tissue palpation and tearing'

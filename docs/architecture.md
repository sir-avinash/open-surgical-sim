# Architecture

The package `surgical_sim` keeps task definitions, physics, rendering and learning in separate layers. Importing `surgical_sim` is cheap:
`make` and `register_gymnasium` are resolved on first use, and heavy modules (Isaac, Warp kernels, Torch) load only when needed.

## Package map

| Package | What it is | Key public names |
| --- | --- | --- |
| `surgical_sim.backends` | Physics on Newton/MuJoCo-Warp: SurRoL URDF articulations, contact and constraint solvers, force-capped attachments. | `NewtonRobot` (robot + scene + stepping), `CoupledContactMotor`, `SourceResponseMotor`, `WarpResponseMotor`, `BoundedWeld`, `WarpBoundedWeld`, `WorldTarget`, `ContactManifold` (persistent contact witnesses ported from Bullet 3.2.7), `solve_motor_contact_rows`, `solve_motor_contact_batch` (Warp), `MatchBoardContactProfile` |
| `surgical_sim.robots` | PSM/ECM kinematics and control. | `UrdfKinematics` (forward/inverse kinematics from a URDF), `PsmPair` (two PSMs, ten-value action), `psm_source_ik`, `CameraVelocityController`, `camera_matrices` |
| `surgical_sim.tasks` | Engine-independent task semantics: goals, rewards, oracles, attachment lifecycles. No simulator imports. | `contracts.success`, `contracts.sparse_reward`, `contracts.psm_action_target`, `contracts.needle_reach_oracle`, `oracle.oracle_action`, `catalog.catalog` |
| `surgical_sim.envs` | The task environments (Newton runtimes) and the registry. | `make`, `register_gymnasium`, `RUNTIMES`, `DEV_RUNTIMES`, `RuntimeSpec`, `psm.PsmEnv` (base of the single-arm tasks), `gymnasium_adapter.SurrolEnv` |
| `surgical_sim.rendering` | Isaac Sim views of Newton scenes: RGB, depth, object masks, video. | `factory.create_view`, `IsaacEcmCamera`, `NewtonUsdScene`, `RgbVideo`, `SourceECMView`, `LegacyRenderAdapter`, `DevManualTissueView` |
| `surgical_sim.softbody` | Warp MPM tissue and its coupling to rigid bodies. | `SurrolMPM`, `MovingCollisionField`, `NewtonCollider`, `newton_colliders`, `TissueSurface`, `reconstruct_surface`, `stretch_break.measure_and_break`, `DevTissueLoop` |
| `surgical_sim.input` | Key translation for the manual tissue scene. | `tissue_input`, `apply_tissue_input`, `TissueKeyState`, `IsaacTissueKeyboard` |
| `surgical_sim.learning` | Agents, replay, demonstrations, checkpoints, MPI, sequence models. | `make_agent`, `collect_episode`, `save_episodes`, `load_episodes`, `training.TrainingSession`, `distributed.DistributedTrainingSession`, `sequence.goal_conditioned` |
| `surgical_sim.studio` | Browser teleoperation app. | `session.StudioSession`, `rig.Rig`, `server.create_app`, `catalog` |
| `surgical_sim.cli` | The `surgical-sim` command. | `main` |
| `surgical_sim.assets`, `surgical_sim.warp_cache` | Pinned SurRoL assets and the Warp kernel cache location. | `asset_path`, `verify`, `inventory`, `warp_cache_dir` |

## Data flow of one environment step

`env.step(action)` for a single-arm task (`envs/psm.py`, `PsmEnv`):

1. `_set_action` validates the 5-vector, then `tasks.contracts.psm_action_target` turns it into a target pose for the tool (clipped to the
   workspace limits, scaled by the scene scale 5).
2. `robots.kinematics.UrdfKinematics.inverse` solves the arm joints for that pose.
3. `NewtonRobot.command` sets joint targets (and the jaw angle) on the Newton model.
4. 48 calls of `NewtonRobot.step()` advance physics by 0.2 s (1/240 s each): the motor controller (`controller_factory`) computes joint
   efforts, contacts come from MuJoCo-Warp, and optional solvers add coupled motor/contact rows and force-capped attachments.
5. `_step_callback` runs the task logic (for example attachment creation and release).
6. `_get_obs` reads link poses from the model; `tasks.contracts.sparse_reward` and `success` give the reward and `info['is_success']`.

Two-arm tasks do the same through `robots.psm_pair.PsmPair` with a ten-value action. Tasks differ in `_scene` (what is added to the Newton
builder), `_sample_goal`, `_step_callback` and the oracle; see [extending.md](extending.md).

## Rendering

Rendering needs a running Isaac Sim application and stage. Views are optional and lazy; Newton stays the only physics owner and views only copy poses
into USD.

```python
import gymnasium as gym
import omni.usd
from surgical_sim import register_gymnasium

register_gymnasium()
env = gym.make("surgical_sim_dev/NeedlePickRL-v0", allow_experimental=True,
               render_mode="rgb_array", render_stage=omni.usd.get_context().get_stage())
observation, info = env.reset(seed=0)
rgb = env.render()          # uint8 RGB from the source external camera (480 x 640 x 3)
env.close()
```

The view is created on first render, rebuilt after a reset that changes the Newton model, and closed with the wrapper; rendering never steps physics.
For direct RGB/depth/mask access use `surgical_sim.rendering.factory.create_view(env, stage)` and `view.capture()`, and close the view before its
environment. ECM views default to 256 x 256 and external views to 640 x 480; `width` and `height` are accepted. Unsupported task/view combinations raise.
`surgical-sim rollout ... --video PATH.mp4` streams frames to H.264 without keeping the episode in memory (`rendering.video.RgbVideo`).

## Soft body

`SurrolMPM` is a Warp port of the SurRoL Dev MPM solver (quadratic B-spline APIC, compressible Neo-Hookean stress, dense grid). It works in
normalised unit-grid coordinates and runs on `cpu` or `cuda:0`:

```python
import numpy as np
from surgical_sim.softbody.mpm import SurrolMPM

rng = np.random.default_rng(0)
points = rng.uniform(0.4, 0.6, (2000, 3))           # normalised unit-grid coordinates
tissue = SurrolMPM(points, grid_size=32, device="cpu")
tissue.step(substeps=5)
print(tissue.positions().shape)                      # (2000, 3)
```

Rigid bodies act on the tissue through `MovingCollisionField`: refresh it from the current Newton state before each tissue frame.

```python
from surgical_sim.softbody.collision import MovingCollisionField, NewtonCollider, newton_colliders

field = MovingCollisionField(tissue, base=tissue_base, scale=1.)
bindings = [NewtonCollider(body_index, dimensions=(width, depth, height))]
field.update(newton_colliders(robot.model, robot.state, bindings, base=field.base))
tissue.step(substeps=25, threshold=.05)
```

Box distance is unsigned, contact is sticky and does not push back on the rigid bodies, and collision thresholds should be at or below 0.05. Use
`scale=1`. A sampled SDF collider is a cubic array with `dimensions=None`. `softbody.surface.reconstruct_surface` extracts a render mesh and
`softbody.colors.source_deformation_colors` colours it by deformation.

`softbody.stretch_break` is a stand-alone Warp kernel for tearing: one thread per element takes the largest `|x_a - x_b| / rest` over the
element's edges and clears the element in `active` when that ratio is greater than the threshold. It works on plain arrays, so any soft body can
use it, and `measure_and_break_numpy` is the reference implementation. Rest lengths at or below `1e-8` are skipped, an edge whose length is NaN
never breaks its element and is counted in `counters[NAN_ELEMENTS]`, and broken elements stay broken. The kernel is adapted from NVIDIA
i4h-physics-simulation (see [NOTICE](../NOTICE)).

```python
import numpy as np
import warp as wp
from surgical_sim.softbody.stretch_break import BROKEN, measure_and_break

positions = wp.array(np.array([[0, 0, 0], [1, 0, 0], [3.5, 0, 0]], np.float32), dtype=wp.vec3)
edges = wp.array(np.array([[0, 1], [1, 2]], np.int32), dtype=wp.vec2i)  # node pairs
element_edges = wp.array(np.array([[0, -1], [0, 1]], np.int32), dtype=wp.int32)  # edge indices per element, -1 pads
rest = wp.array(np.array([1, 1], np.float32), dtype=wp.float32)
active = wp.array(np.array([1, 1], np.int32), dtype=wp.int32)
stretch, counters = measure_and_break(positions, edges, element_edges, rest, active, threshold=2.0)
print(stretch.numpy(), active.numpy(), counters.numpy()[BROKEN])  # [1.  2.5] [1 0] 1
```

## Backends in brief

Bodies come from the SurRoL URDFs with their convex components and primitive colours preserved; inertia and contact-breaking thresholds follow
Bullet's compound-AABB policy (`backends/source_inertia.py`, `source_contact_threshold.py`); grasps use force-capped attachments
(`backends/bounded_weld.py`, `world_target.py`) rather than teleportation. Contact configuration is set with `NewtonRobot(contact_profile=...)`
and the motor/contact controller through the environment's `controller_factory` argument.

# Tasks

Tasks are ported from [SurRoL](https://github.com/med-air/SurRoL) and run as Newton/Warp physics on the CPU. A task has a *source revision*
(`main`: the original benchmark; `dev`: the additional and reinforcement-learning variants) and a string id. The registry is
`surgical_sim.envs.RUNTIMES` (main) and `surgical_sim.envs.DEV_RUNTIMES` (dev); `surgical-sim tasks` prints it.

All goal-conditioned tasks return a dict observation `{observation, achieved_goal, desired_goal}`, take actions in `[-1, 1]`, and
reward `-1` per step until the goal is reached (sparse reward, `info['is_success']`).

## Environment ids

"Action" is the length of the action vector (for the PSM tasks: Cartesian x/y/z delta, yaw and jaw per arm). "Obs" is the length of the
`observation` vector. Horizon is the default number of actions per episode. Tasks marked *experimental* need `allow_experimental=True`.

| id | source | what the task is | action | obs | horizon | notes |
| --- | --- | --- | --- | --- | --- | --- |
| `NeedleReach-v0` | main | one PSM moves its tool tip to a goal point | 5 | 7 | 50 | stable |
| `ECMReach-v0` | main, dev | the endoscope camera arm moves to a target | 3 | 6 | 50 | main stable; dev experimental |
| `MisOrient-v0` | main, dev | orient the endoscope in the cube scene (1-D misorientation goal) | 1 | 9 | 50 | main stable; dev experimental |
| `GauzeRetrieve-v0` | main | grasp a (rigid) gauze and bring it to the goal | 5 | 19 | 50 | experimental |
| `NeedlePick-v0` | main | pick up the needle and lift it to the goal | 5 | 19 | 50 | experimental |
| `PegTransfer-v0` | main | transfer a block from one peg to another | 5 | 19 | 50 | experimental |
| `NeedleRegrasp-v0` | main | two PSMs regrasp the needle | 10 | 35 | 50 | experimental |
| `BiPegTransfer-v0` | main | two-arm block transfer between pegs | 10 | 35 | 50 | experimental |
| `StaticTrack-v0` | main, dev | keep a static target centred in the endoscope image | 3 | 10 | 50 | main needs an Isaac stage (segmentation masks); dev runs without Isaac |
| `ActiveTrack-v0` | main, dev | the same for a moving target (not a goal/HER task, flat observation) | 3 | 10 | 500 | main needs Isaac; dev runs without Isaac; nondeterministic |
| `NeedleReachRL-v0` | dev | NeedleReach with the Dev action/observation interface | 5 | 7 | 50 | experimental |
| `GauzeRetrieveRL-v0` | dev | GauzeRetrieve, Dev version | 5 | 19 | 50 | experimental |
| `NeedlePickRL-v0` | dev | NeedlePick with the fixed Dev needle and goal | 5 | 19 | 50 | experimental |
| `PegTransferRL-v0` | dev | PegTransfer, Dev version | 5 | 19 | 50 | experimental |
| `NeedleRegraspRL-v0` | dev | NeedleRegrasp, Dev version | 10 | 35 | 50 | experimental |
| `BiPegTransferRL-v0` | dev | BiPegTransfer, Dev version (oracle returns a tuple) | 10 | 35 | 100 | experimental |
| `PickAndPlaceRL-v0` | dev | pick up two objects and place them on plates (6-D goal) | 5 | 31 | 100 | experimental |
| `MatchBoardRL-v0` | dev | place the pieces onto the match board | 5 | 20 | 100 | experimental |
| `MatchBoardPanelRL-v0` | dev | match-board scene with a letter C and a three-lid board (6-D goal) | 5 | 31 | 100 | experimental |
| `BiPegBoardRL-v0` | dev | two-arm peg board transfer | 10 | 35 | 100 | experimental |

Every task above except the main tracking tasks runs without Isaac Sim and without a GPU; creating one takes a few seconds to about a
minute the first time (Warp compiles kernels into the cache directory). Rendering needs Isaac Sim (see below). The observation sizes above
were read from the environments on CPU.

## Create and step an environment

```python
from surgical_sim import make

env = make("NeedleReach-v0", seed=0)                 # legacy 4-value step API
obs = env.reset(seed=0)
for _ in range(env.max_episode_steps):
    action = env.get_oracle_action(obs)              # scripted oracle; any 5-vector in [-1, 1] works too
    obs, reward, done, info = env.step(action)
    if done or info["is_success"]:
        break
env.close()
```

Choose a revision with `source=`. `source="dev"` never falls back to main, and an unknown revision raises. Experimental ids need
`allow_experimental=True`:

```python
env = make("NeedleReachRL-v0", source="dev", allow_experimental=True, seed=0)
```

Gymnasium (five-value step API) uses two namespaces, `surgical_sim/` for main and `surgical_sim_dev/` for dev:

```python
import gymnasium as gym
from surgical_sim import register_gymnasium

register_gymnasium()
env = gym.make("surgical_sim_dev/NeedleReachRL-v0", allow_experimental=True, seed=0)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Notes: `BiPegTransferRL-v0`'s `get_oracle_action` returns `(action, progress_index)`; use
`surgical_sim.tasks.oracle.oracle_action(env, obs)` to get the action from any task. The Dev tracking tasks default to a zero-image
projection path; `observation_mode="isaac"` renders real ECM images and needs a running Isaac application.

## Command line

```bash
surgical-sim tasks                                           # list the registered runtimes
SIM_MODULE=surgical_sim.cli bash scripts/run_surrol.sh rollout NeedleReach-v0
SIM_MODULE=surgical_sim.cli bash scripts/run_surrol.sh rollout NeedleRegrasp-v0 --experimental --seed 2
SIM_MODULE=surgical_sim.cli bash scripts/run_surrol.sh rollout NeedleReachRL-v0 --source dev --experimental --reset --full-horizon
```

`rollout` runs the scripted oracle and prints a JSON report. `--reset` runs the seeded reset (including settling) first, `--full-horizon`
continues after the first success, and `--video out.mp4` records the camera view (needs Isaac Sim and ffmpeg; it refuses to overwrite a file).
The launcher `scripts/run_surrol.sh` is only needed for the NCCL preload and thread limits; `python -m surgical_sim.cli rollout ...`
works when Torch is not imported.

## Rendering and video

Rendering needs an Isaac Sim 6.0.1 application with a stage. Pass `render_mode="rgb_array"` and `render_stage=<usd stage>` to
`gym.make` for the Dev tasks, then call `env.render()` for a uint8 RGB frame; or use
`surgical_sim.rendering.factory.create_view(env, stage)` for RGB, depth and object masks (see [architecture.md](architecture.md)).

## Replay drivers for the unregistered variants

The interactive variants (Needle the Rings, Pick and Place, Peg Board and Match Board in their original, haptic, full-DoF and full-haptic
input styles) are driven by a JSON trace of device samples or matrix commands. Example traces are in `examples/`.

```bash
surgical-sim needle-rings --variant original --steps 5 --output out.json
surgical-sim match-board --variant haptic --trace examples/match-board/haptic.json --steps 2 --output out.json
```

`pick-place-full`, `peg-board-full`, `pick-place-org` and `peg-board-org` work the same way (`surgical-sim <command> --help`). The step budget
is a rollout budget chosen by you, not a task horizon, and the JSON report lists the per-step rows.

## Manual tissue scene

```bash
SIM_MODULE=surgical_sim.cli bash scripts/run_surrol.sh tissue --seed 0 --frames 12 --device cuda:0 --deformation-colors
SIM_MODULE=scripts.run_dev_tissue bash scripts/run_surrol.sh --interactive
```

This needs Isaac Sim and a CUDA GPU (the tissue solver runs in Warp on `cuda:0`). Keys: `q/e`, `a/d`, `z/x` move along the three axes,
hold `c` to close the jaw, `r` resets the needle and `t` resets the tissue; `--camera inspection` selects a wider view.

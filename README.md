# open-surgical-sim

A surgical-robotics simulator built on NVIDIA Isaac Sim 6.0.1, [Newton](https://github.com/newton-physics/newton) 1.2.1 and
[NVIDIA Warp](https://github.com/NVIDIA/warp) 1.13.0, plus `vantage`: seven surgical tasks (peg transfer, a bimanual handover, needle pick,
needle regrasp, pick-and-place, needle rings and a soft grape peel) with scripted oracles, strict checks that say what physically moves
each object, and a vision-only controller. The simulator ports tasks from [SurRoL](https://github.com/med-air/SurRoL) (MIT, Med-AIR@CUHK), loads
dVRK-style PSM/ECM models from the SurRoL URDFs, and adds Warp MPM tissue, learning code and a browser teleoperation studio.
See [Acknowledgements](#acknowledgements) for everything this project builds on.

<p align="center">
  <img src="vantage/docs/media/hero_needle_rings_targets.gif" width="720"
       alt="Four panels of one scripted episode each, from the same fixed camera: a surgical needle is grasped, threaded through a different target ring in each panel (rings 7, 8, 10 and 11, marked by a red ball) and handed over between two tools. 12 seconds of each episode, shown at 6 frames per second instead of the native 10, not sped up.">
</p>

## Tasks

The tasks live in the [`vantage`](vantage/README.md) package. Each runs its oracle on CPU physics (the grape needs a CUDA device for its soft
body) and has a short name for `python -m vantage episode --task <name>`. "Weld-assisted" means a force-capped weld forms while both jaws
touch the object and carries it; the jaws are in contact, but friction is not what holds the object. Counts are oracle successes on the
task's own seeds, measured privately; [vantage/docs/tasks.md](vantage/docs/tasks.md) has the full table, including results on randomised seeds.

| name | task | oracle gate | what holds the object | known limit |
| --- | --- | --- | --- | --- |
| `peg` | carry a block to the target peg and seat it | 24/24 (strict) | weld-assisted, cap 10 | a few seeds release the block 1 mm above its seat |
| `bipeg` | hand a block between two arms to a far peg | 11/12 (strict) | weld-assisted, cap 10 | one seed aborts at the handover; 10/12 on randomised seeds |
| `needlepick` | pinch a needle by its blunt end and carry it to the image centre | 36/36 | weld-assisted, cap 20 | 9/12 on randomised seeds (low-friction lift stalls) |
| `regrasp` | hand a needle over and turn it tip-up | 16/16 | weld-assisted, cap 20 | success flickers on some seeds, so episodes end at first success |
| `pickplace` | set two objects in their pots | 11/12 (strict) | weld-assisted, cap 10 | one seed has no two-jaw grasp |
| `rings` | thread a needle through a chosen ring with two handovers | 24/24; each of the 6 rings 3/3 | weld-assisted, cap 20 | handover and end pose are the same for every target ring; 10/12 on randomised seeds |
| `grape` | peel a pre-cut skin strip off a soft grape | 24/24 | **proxy**: scripted anchor snaps and a tip-gated seam release, no flap-jaw collision | the soft body can diverge at some stiffness and damping draws |

<table>
  <tr>
    <td align="center"><img src="vantage/docs/media/peg.gif" width="300" alt="One tool lifts a pink triangular block off a peg of a board, carries it across the board and sets it down on another peg. 7 seconds at the recorded 5 frames per second, not sped up."><br><code>peg</code></td>
    <td align="center"><img src="vantage/docs/media/bipeg.gif" width="300" alt="Two tools hand a pink block from one to the other above a board of pegs. 8 seconds at the recorded 5 frames per second, not sped up."><br><code>bipeg</code></td>
    <td align="center"><img src="vantage/docs/media/pickplace.gif" width="300" alt="One tool picks up a small pink three-armed object and sets it down in a pink pot, then lifts away. 7 seconds at the recorded 5 frames per second, not sped up."><br><code>pickplace</code></td>
  </tr>
</table>

Strict success for the three rigid tasks is judged after the release and retreat; the checks are explained in
[vantage/docs/oracles-and-validation.md](vantage/docs/oracles-and-validation.md).

## Quick start

```bash
pip install -e . -e vantage
python -m scripts.fetch_surrol_assets                    # pinned SurRoL task assets (SHA-256 verified)
python -m vantage episode --task needlepick --seed 0     # CPU, about 20 s after the first-run kernel compile
```

```python
from vantage.tasks.registry import make_task

run = make_task('needlepick', seed=0)
obs = run.reset()
for step in range(run.max_steps):
    obs, reward, done, info = run.env.step(run.policy(obs))
    if info['is_success'] or done:
        break
print(step + 1, info['is_success'])
run.env.close()
```

## Vision-only controller

`vantage.visuomotor` drives the needle-rings task from a stereo camera pair, the tools' own poses and jaw angles, and fixed geometry
priors; it receives no simulator state and runs in a sandboxed process. It is not a learned policy, it uses clean renders, and it is weld-assisted
like the oracle. On a dozen fresh centre-ring seeds it succeeded 11 times (the oracle 12), and it was weaker on the far-row rings
([vantage/docs/visuomotor.md](vantage/docs/visuomotor.md)).

<p align="center">
  <img src="vantage/docs/media/visuomotor_ring8.gif" width="640"
       alt="Left: the left camera image of a needle-rings episode. Right: the same image with the controller's detections drawn on it (ball, ring and axis, needle arc with its sharp end marked, tool frames and the current stage name). Ring 8, seed 0, 25 seconds at 5 frames per second instead of the native 10, not sped up.">
</p>

## Dataset

`vantage.dataset` turns the oracle episodes of the seven tasks into multi-view image data with exact labels: one physics rollout per episode,
ten fixed cameras rendered from that same trajectory (two of them from a held-out viewpoint region), and per-episode randomization of friction,
mass, stiffness, tool start, lights, colours, textures and camera pose. A torch loader serves windows of context and future frames, multi-view
groups, load-time label noise and crop-aware augmentation. Nothing is trained here: `vantage/training` and `vantage/models` are placeholders.

<p align="center">
  <img src="vantage/docs/media/dataset_grid_ep0_t10.png" width="900"
       alt="A grid with one row per task (peg, bipeg, needlepick, regrasp, pickplace, rings, grape) and ten columns, one per camera view, at one time step of episode 0. Tables, lights and object colours differ between rows; the last two columns are outlined as held-out viewpoints. The bipeg row is labelled FAILED, the others ok.">
</p>

<p align="center">
  <img src="vantage/docs/media/dataset_grid_ep0.gif" width="900"
       alt="The same grid in motion, seconds 2 to 12 of the 67-second grid video at 6 frames per second instead of the native 10, not sped up: in every row the tools move the same objects as seen from ten viewpoints.">
</p>

```bash
python -m vantage synthetic --out syn                   # a small dataset with the real layout, no simulator or GPU
python -m vantage generate --ep 0 --out raw --seed-base 2000 --fixes default --scene-rules      # one wave of all seven tasks (Isaac Sim, GPU)
python -m vantage assemble --out ds --task peg=raw/episodes/peg --task bipeg=raw/episodes/bipeg # ... and so on: one --task NAME=DIR for each task
python -m vantage validate --dataset-dir ds --skip-bench
```

```python
import numpy as np
from vantage.dataset.loader import VantageDataset

ds = VantageDataset('syn', tasks=['SynthTwo'], split='train', W=10, context=4, views=2)
item = ds.get(ds.draw_key(np.random.default_rng(0)))
print(item['future'].shape)        # torch.Size([2, 10, 3, 256, 256]): two cameras, ten future frames
```

Status, stated plainly: on fresh seeds three of the seven oracles (bipeg, needlepick, rings) stay below a 90% success gate under randomization,
all six rigid tasks are weld-assisted and the grape is a proxy, the grape soft body can diverge at some stiffness and damping draws, and a few
registered checks (camera reprojection per camera, object contrast, one multi-view group check) are not met everywhere. The numbers are in
[vantage/docs/dataset.md](vantage/docs/dataset.md); this repository ships the code and tests, not data.

## Where things are

| package | role |
| --- | --- |
| `surgical_sim` | the simulator: Newton/Warp backends, PSM and ECM robots, SurRoL task ports, rendering adapters, learning, the studio |
| `vantage` | the seven tasks, oracles, strict validation, the vision-only controller and the dataset pipeline; depends on `surgical_sim`, never the other way round |

`vantage` is a separate top-level package with its own `vantage/pyproject.toml` (`vantage-wam`) so it can move to its own repository. The root
`pyproject.toml` installs the simulator alone.

## Documentation

| Guide | Contents |
| --- | --- |
| [vantage/README.md](vantage/README.md) | what `vantage` is, install, layout |
| [vantage/docs/tasks.md](vantage/docs/tasks.md) | the seven tasks, status table, how to run and record each |
| [vantage/docs/oracles-and-validation.md](vantage/docs/oracles-and-validation.md) | strict grip, Rule C, the causality meter, what each check shows |
| [vantage/docs/visuomotor.md](vantage/docs/visuomotor.md) | input contract and how to run the vision-only controller |
| [vantage/docs/dataset.md](vantage/docs/dataset.md) | file layout, columns, randomization, generating, reading and validating the dataset |
| [vantage/docs/extending.md](vantage/docs/extending.md) | adding a task, a check or a randomization factor |
| [docs/getting-started.md](docs/getting-started.md) | simulator install extras, environment variables, first run, tests |
| [docs/tasks.md](docs/tasks.md) | every simulator task id, how to create, run, render and record it |
| [docs/architecture.md](docs/architecture.md) | package map, the data flow of one step, rendering, soft body |
| [docs/learning.md](docs/learning.md) | training, evaluating and resuming agents, MPI, sequence models |
| [docs/studio.md](docs/studio.md) | the browser teleoperation studio |
| [docs/extending.md](docs/extending.md) | adding a task, a robot or a test to the simulator |

![Teleoperation studio](docs/media/studio-overview.png)

## Install

Install Isaac Sim 6.0.1 yourself (it is proprietary NVIDIA software, not redistributed here) in a Python 3.12 environment, then:

```bash
pip install -e .                    # the simulator
pip install -e . -e vantage         # the simulator and vantage
pip install -e ".[deformable]"      # tissue surfaces and colours
pip install -e ".[learning]"        # also [learning-mpi], [learning-sequence], [studio]
python -m scripts.fetch_surrol_assets   # download the pinned SurRoL task assets (SHA-256 verified)
```

The launchers in `scripts/` use `$SIM_PYTHON` (default `python3`). Export `OMNI_KIT_ACCEPT_EULA=YES` yourself once you have read and
accepted NVIDIA's licence. See [docs/getting-started.md](docs/getting-started.md) for details.

## Tests

```bash
SIM_MODULE=scripts.check_cpu_tests OMP_NUM_THREADS=1 bash scripts/run_surrol.sh    # the simulator's CPU suite
python -m unittest discover -s vantage/tests -p "test_*.py"                          # vantage's fast CPU suite
VANTAGE_SLOW=1 python -m unittest discover -s vantage/tests -p test_episode_smoke.py   # one oracle episode per task
```

The CPU suites check the behaviour of the shipped code: backends and constraint solvers, robot kinematics, task contracts and replays,
rendering adapters, soft-body maths, the learning stack, the studio's server and rig, and vantage's geometry, strict-grip logic, meters,
perception and dependency rules. They need no network access or SurRoL sources except the opt-in episode tests. Tests that need a CUDA device
are skipped on CPU-only machines.

The suites reach the *Resolved* and *Launchable* readiness levels (names, imports and entry points exist; physics scenes build and step).
Only the opt-in `VANTAGE_SLOW=1` tests run a complete episode and assert success: one seed-0 oracle episode per vantage task, which is
*Rollout-validated* for that task and seed and for nothing wider. The levels follow NVIDIA's i4h-workflow-validate skill; see [VALIDATION.md](VALIDATION.md).

## Licence

open-surgical-sim is released under the [Apache License 2.0](LICENSE) ([NOTICE](NOTICE)). Third-party licence texts for code
adapted in this repository are in [licenses/](licenses/README.md). The Isaac Sim distribution and downloaded
SurRoL assets are **not** covered by this licence and are not redistributed; see below.

## Acknowledgements

This project stands on the work below. Licences were checked against each upstream repository's licence file (via the GitHub
API) or package metadata on 2026-12-14 (the NVIDIA, ORBIT-Surgical, SuFIA-BC, dvrk_env and AMBF rows on 2026-12-17); the last column says what is and is not redistributed here.

| Project | Licence | What we use it for | Redistributed here? |
| --- | --- | --- | --- |
| [SurRoL](https://github.com/med-air/SurRoL), Med-AIR@CUHK (`med-air/SurRoL`) | MIT | The benchmark whose tasks, oracles, kinematic conventions and state-based/sequence learning code we port and compare against. Upstream commits are pinned in `assets/surrol.lock.json`; its assets are downloaded and SHA-256 checked. | Ported/adapted code under `surgical_sim/learning/` and the task ports, with the MIT notice (`licenses/surrol-MIT.txt`). Upstream sources and assets are **not** included; `scripts/fetch_surrol_assets.py` downloads the pinned task assets. |
| [Bullet Physics](https://github.com/bulletphysics/bullet3) / [PyBullet](https://pybullet.org) 3.2.7, Erwin Coumans | zlib | SurRoL's physics engine; our contact manifold, friction cone and contact basis are ported from Bullet 3.2.7, and PyBullet 3.2.7 serves as the reference implementation the ports are compared against. | Ported formulas only; zlib text and source pin in `licenses/`. Bullet source is not included. |
| [Newton](https://github.com/newton-physics/newton) (`newton-physics/newton`) | Apache-2.0 | Rigid-body, articulation and contact solver (pinned 1.2.1). | No; installed as a dependency. |
| [NVIDIA Warp](https://github.com/NVIDIA/warp) (`NVIDIA/warp`) | Apache-2.0 | GPU/CPU kernels for contact, motor constraints and the MPM tissue solver (pinned 1.13.0). | No; installed as a dependency. |
| [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim) | The GitHub source is Apache-2.0, but the `isaacsim` pip distribution we run is **proprietary** NVIDIA software (PyPI: "NVIDIA Proprietary Software"), and building or running it needs further components under [NVIDIA's additional software and materials licence](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/) | Rendering, USD stage handling and the viewer/cameras (6.0.1). | **No, not redistributed and not permissively licensed.** You install it yourself and accept NVIDIA's EULA. |
| [OpenAI GPT-2](https://github.com/openai/gpt-2) | Modified MIT (GitHub reports "Other") | Architecture behind the sequence (decision-transformer) backbone. | Not the OpenAI code or weights. |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | `surgical_sim/learning/sequence/gpt2.py` derives from its GPT-2 implementation (via SurRoL); the library (pinned 4.40.2) is a dependency of the `learning-sequence` extra. | Adapted file with the Apache-2.0 notice (`licenses/gpt2-Apache-2.0.txt`). |
| [LeWAM](https://le-wam.github.io/) ([`MinghaoFu/lewam`](https://github.com/MinghaoFu/lewam)) | MIT | Latent world-action-model baseline: the dataset's `to_trajectory_dataset` adapter reads a LeWAM checkout through `LEWAM_ROOT`. No LeWAM code is included in this tree. | No. |
| [NVIDIA Isaac for Healthcare i4h-workflows](https://github.com/isaac-for-healthcare/i4h-workflows) and [i4h-physics-simulation](https://github.com/isaac-for-healthcare/i4h-physics-simulation) | Apache-2.0 (both, v0.10.0) | Ideas for the readiness vocabulary in [VALIDATION.md](VALIDATION.md) and the stretch-break pattern in `surgical_sim/softbody/stretch_break.py`, which is adapted from `numerical_sim/physics/.../mechanics/stretch_breaking.py` (commit `fbbf6cf`). The GrapePeel skin-strip welds in `vantage/tasks/grape_peel.py` use that kernel to measure edge stretch. | The adapted, changed kernel file only, with the Apache-2.0 text (`licenses/i4h-Apache-2.0.txt`) and a NOTICE entry. Upstream assets and other sources are **not** redistributed. |
| [ORBIT-Surgical](https://github.com/orbit-surgical/orbit-surgical) (Yu et al., ICRA 2024, [doi:10.1109/ICRA57147.2024.10611637](https://doi.org/10.1109/ICRA57147.2024.10611637)) and [SuFIA-BC](https://github.com/orbit-surgical/sufia-bc) (Moghani et al., ICRA 2025, [doi:10.1109/ICRA55743.2025.11127797](https://doi.org/10.1109/ICRA55743.2025.11127797)) | ORBIT-Surgical: `LICENCE` file with a BSD-3-Clause SPDX header (the GitHub API reports "NOASSERTION"). SuFIA-BC: no licence file found. | The lineage that the i4h-workflows documentation asks users of its laparoscopic workflows to cite. No code or assets from either project are used. | No. |
| [WPI-AIM dvrk_env](https://github.com/WPI-AIM/dvrk_env) and [AMBF](https://github.com/WPI-AIM/ambf) | No licence file found (the GitHub API reports none for either) | Origin of the PSM and ECM URDFs and meshes that SurRoL ships. We do not claim a licence for them. | No. The models are downloaded from SurRoL by `scripts/fetch_surrol_assets.py`. |
| Vertex Block Descent, A. H. Chen, Z. Liu, Y. Yang and C. Yuksel, ACM Transactions on Graphics 43(4), Art. 116, SIGGRAPH 2024, [doi:10.1145/3658179](https://doi.org/10.1145/3658179) | Paper (not code) | The soft-body method behind Newton's VBD solver, which steps the GrapePeel grape and skin strip. | n/a |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 | Web server for the browser teleoperation studio (`studio` extra). | No; installed as a dependency. |
| [three.js](https://github.com/mrdoob/three.js) | MIT | In-browser 3D viewer of the studio. | Yes: `three.module.min.js` and `OrbitControls.js` under `surgical_sim/studio/static/vendor/` with the MIT notice (`licenses/threejs-MIT.txt`). |

Verification notes: every GitHub link above resolved and its licence was read from the repository's licence file on 2026-12-14
(2026-12-15 for i4h-physics-simulation, whose `stretch_breaking.py` was also confirmed to exist), except where this README says otherwise.
The Vertex Block Descent title, authors, journal, volume/issue and year were confirmed through OpenAlex; the article number (116) and the SIGGRAPH
venue are as cited by the authors and were not independently confirmed because the ACM page blocks automated access (HTTP 403). Bullet's repository reports "NOASSERTION" because its licence file states "zlib, except
for the files under `Extras` and `examples/ThirdPartyLibs`"; GPT-2's reports "Other" (Modified MIT).

## Citation

If you use open-surgical-sim, please cite it (GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff)):

```bibtex
@software{siravuru_open_surgical_sim_2026,
  title   = {open-surgical-sim: a surgical simulator on Isaac Sim, Newton and Warp},
  author  = {Siravuru, Avinash},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/sir-avinash/open-surgical-sim},
  license = {Apache-2.0}
}
```

The tasks and learning code build on SurRoL, Newton and NVIDIA Warp; please also cite the works listed under Acknowledgements where they apply.

# open-surgical-sim

A surgical-robotics simulator built on NVIDIA Isaac Sim 6.0.1, [Newton](https://github.com/newton-physics/newton) 1.2.1 and
[NVIDIA Warp](https://github.com/NVIDIA/warp) 1.13.0. It provides Gymnasium-style surgical training tasks ported from
[SurRoL](https://github.com/med-air/SurRoL) (MIT, Med-AIR@CUHK), dVRK-style PSM/ECM models loaded from the SurRoL URDFs, Warp MPM
deformable tissue, state-based and sequence learning code, and a browser teleoperation studio. See [Acknowledgements](#acknowledgements)
for everything this project builds on.

![Teleoperation studio](docs/media/studio-overview.png)

## Install

Install Isaac Sim 6.0.1 yourself (it is proprietary NVIDIA software, not redistributed here) in a Python 3.12 environment, then:

```bash
pip install -e .                    # core
pip install -e ".[deformable]"      # tissue surfaces and colours
pip install -e ".[learning]"        # also [learning-mpi], [learning-sequence], [studio]
python -m scripts.fetch_surrol_assets   # download the pinned SurRoL task assets (SHA-256 verified)
```

The launchers in `scripts/` use `$SIM_PYTHON` (default `python3`). Export `OMNI_KIT_ACCEPT_EULA=YES` yourself once you have read and
accepted NVIDIA's licence. See [docs/getting-started.md](docs/getting-started.md) for details.

## Quick start

```bash
surgical-sim --help
surgical-sim tasks                                        # registered runtimes
SIM_MODULE=surgical_sim.cli bash scripts/run_surrol.sh rollout NeedleReach-v0
```

```python
from surgical_sim import make

env = make("NeedleReach-v0", seed=0)
obs = env.reset(seed=0)
obs, reward, done, info = env.step(env.get_oracle_action(obs))
env.close()
```

## Documentation

| Guide | Contents |
| --- | --- |
| [docs/getting-started.md](docs/getting-started.md) | install extras, environment variables, first run, tests |
| [docs/tasks.md](docs/tasks.md) | every task id, how to create, run, render and record it |
| [docs/architecture.md](docs/architecture.md) | package map, the data flow of one step, rendering, soft body |
| [docs/learning.md](docs/learning.md) | training, evaluating and resuming agents, MPI, sequence models |
| [docs/studio.md](docs/studio.md) | the browser teleoperation studio |
| [docs/extending.md](docs/extending.md) | adding a task, a robot or a test |

## Tests

```bash
SIM_MODULE=scripts.check_cpu_tests OMP_NUM_THREADS=1 bash scripts/run_surrol.sh
```

The CPU suite checks the behaviour of the shipped code: backends and constraint solvers, robot kinematics, task contracts and replays,
rendering adapters, soft-body maths, the learning stack and the studio's server and rig. It needs no network access or SurRoL sources. Tests
that need a CUDA device are skipped on CPU-only machines.

The suite reaches the *Resolved* and *Launchable* readiness levels (names, imports and entry points exist; physics scenes build and step) but
not *Rollout-validated* (completed episodes with inspected results). The levels follow NVIDIA's i4h-workflow-validate skill; see
[VALIDATION.md](VALIDATION.md).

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
| [NVIDIA Isaac for Healthcare i4h-workflows](https://github.com/isaac-for-healthcare/i4h-workflows) and [i4h-physics-simulation](https://github.com/isaac-for-healthcare/i4h-physics-simulation) | Apache-2.0 (both, v0.10.0) | Ideas for the readiness vocabulary in [VALIDATION.md](VALIDATION.md) and the stretch-break pattern in `surgical_sim/softbody/stretch_break.py`, which is adapted from `numerical_sim/physics/.../mechanics/stretch_breaking.py` (commit `fbbf6cf`). | The adapted, changed kernel file only, with the Apache-2.0 text (`licenses/i4h-Apache-2.0.txt`) and a NOTICE entry. Upstream assets and other sources are **not** redistributed. |
| [ORBIT-Surgical](https://github.com/orbit-surgical/orbit-surgical) (Yu et al., ICRA 2024, [doi:10.1109/ICRA57147.2024.10611637](https://doi.org/10.1109/ICRA57147.2024.10611637)) and [SuFIA-BC](https://github.com/orbit-surgical/sufia-bc) (Moghani et al., ICRA 2025, [doi:10.1109/ICRA55743.2025.11127797](https://doi.org/10.1109/ICRA55743.2025.11127797)) | ORBIT-Surgical: `LICENCE` file with a BSD-3-Clause SPDX header (the GitHub API reports "NOASSERTION"). SuFIA-BC: no licence file found. | The lineage that the i4h-workflows documentation asks users of its laparoscopic workflows to cite. No code or assets from either project are used. | No. |
| [WPI-AIM dvrk_env](https://github.com/WPI-AIM/dvrk_env) and [AMBF](https://github.com/WPI-AIM/ambf) | No licence file found (the GitHub API reports none for either) | Origin of the PSM and ECM URDFs and meshes that SurRoL ships. We do not claim a licence for them. | No. The models are downloaded from SurRoL by `scripts/fetch_surrol_assets.py`. |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 | Web server for the browser teleoperation studio (`studio` extra). | No; installed as a dependency. |
| [three.js](https://github.com/mrdoob/three.js) | MIT | In-browser 3D viewer of the studio. | Yes: `three.module.min.js` and `OrbitControls.js` under `surgical_sim/studio/static/vendor/` with the MIT notice (`licenses/threejs-MIT.txt`). |

Verification notes: every GitHub link above resolved and its licence was read from the repository's licence file on 2026-12-14,
except where this README says otherwise. Bullet's repository reports "NOASSERTION" because its licence file states "zlib, except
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

# Getting started

## Requirements

- Python 3.12 and NVIDIA Isaac Sim 6.0.1, installed by you (it is proprietary NVIDIA software and is not part of this repository). Isaac Sim is
  needed only for rendering, video, the keyboard-driven tissue scene and the main tracking tasks; the task physics runs without it.
- Newton 1.2.1 and NVIDIA Warp 1.13.0 (pinned in `pyproject.toml`).
- An NVIDIA GPU for the browser studio and the tissue solver on `cuda:0`. Everything else runs on the CPU.

## Install

```bash
pip install -e .                       # base: numpy, scipy, newton, warp, gymnasium, mujoco, trimesh, Pillow
pip install -e ".[deformable]"         # tissue surfaces and colours (scikit-image, matplotlib)
pip install -e ".[learning]"           # torch, PyYAML
pip install -e ".[learning-mpi]"       # mpi4py (also needs an MPI runtime)
pip install -e ".[learning-sequence]"  # torch, transformers 4.40.2, tokenizers 0.19.1
pip install -e ".[studio]"             # gradio, uvicorn, brotli, scikit-image, matplotlib, trimesh
python -m scripts.fetch_surrol_assets  # download the pinned SurRoL task assets into assets/cache (SHA-256 verified)
```

`fetch_surrol_assets` reads the commits in `assets/surrol.lock.json`; when the cache is already complete it only reports
`verified local cache`. `surgical-sim assets` verifies the cache again and lists the available robot models.

## Environment variables

| Variable | Used by | Meaning |
| --- | --- | --- |
| `SIM_PYTHON` | `scripts/*.sh` launchers | interpreter to run (default `python3` on `PATH`) |
| `SIM_MODULE` | `scripts/run_surrol.sh` | module to run through the launcher (default `scripts.preview_surrol`) |
| `OMNI_KIT_ACCEPT_EULA` | Isaac Sim | export `YES` yourself after reading and accepting NVIDIA's licence; the launchers never set it |
| `SURGICAL_SIM_WARP_CACHE` | package, scripts, tests | Warp kernel cache directory (default: `surgical-sim-warp-cache` under the system temp directory) |
| `STUDIO_PORT`, `STUDIO_WATCH` | `scripts/studio_ctl.sh` | studio port and supervisor switch (see [studio.md](studio.md)) |

The launcher `scripts/run_surrol.sh` sets `PXR_WORK_THREAD_LIMIT=1` and `OPENBLAS_NUM_THREADS=1` and preloads the NCCL library of the Python
environment (importing Torch next to Isaac Sim otherwise fails with an unresolved `ncclDevCommDestroy`). Scripts that do not use Isaac or
Torch also run directly with `python -m`. If `import torch` still fails with an NCCL symbol error when you call the environment's Python directly,
run with `PYTHONNOUSERSITE=1`: packages in the per-user site directory can shadow the environment's CUDA wheels.

## First run

```bash
surgical-sim --help                       # commands: assets, tasks, rollout, tissue and the replay drivers
surgical-sim tasks                        # registered task runtimes as JSON
SIM_MODULE=surgical_sim.cli bash scripts/run_surrol.sh rollout NeedleReach-v0
```

The `rollout` command runs the scripted oracle and prints a JSON report (task, source, whether and when it succeeded, steps). The same thing in
Python:

```python
from surgical_sim import make

env = make("NeedleReach-v0", seed=0)
obs = env.reset(seed=0)
for _ in range(env.max_episode_steps):
    obs, reward, done, info = env.step(env.get_oracle_action(obs))
    if done or info["is_success"]:
        break
env.close()
print(info["is_success"])
```

All task ids, their action and observation sizes and the other commands are in [tasks.md](tasks.md); the package layout is in
[architecture.md](architecture.md); training is in [learning.md](learning.md); adding your own task is in [extending.md](extending.md).

## Tests

```bash
SIM_MODULE=scripts.check_cpu_tests OMP_NUM_THREADS=1 bash scripts/run_surrol.sh
SIM_MODULE=scripts.check_cpu_tests bash scripts/run_surrol.sh --pattern 'test_cli_tasks_fallback.py'   # a subset
python -m unittest discover -s tests -p "test_docs_entry_points.py"                                       # one file
```

`check_cpu_tests` forces CPU variants and first checks that the pinned sequence dependencies (the `learning-sequence` extra) are installed. Many
tests step physical scenes, so the full run is slow; running one process per test file in parallel is much faster. Tests that need a CUDA
device are skipped on CPU-only machines. See [../VALIDATION.md](../VALIDATION.md) for what the suite covers.

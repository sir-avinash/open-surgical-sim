# vantage

`vantage` holds seven surgical tasks with scripted oracles, the strict checks that say what physically moves the objects, a
vision-only controller and a multi-view dataset pipeline. It is a separate top-level package that sits on top of the simulator (`surgical_sim`); `surgical_sim` never imports it,
and `vantage` uses only `surgical_sim`'s public names (both rules are enforced by tests). It is laid out so that it can move to its own
repository, which would then depend on `open-surgical-sim`.

![Needle rings with four different target rings](docs/media/hero_needle_rings_targets.gif)

## Install

```bash
pip install -e . -e vantage        # the simulator, then vantage-wam (import name: vantage)
python -m scripts.fetch_surrol_assets
python -m vantage --help
```

The root `pyproject.toml` installs `open-surgical-sim` alone. `vantage/pyproject.toml` (`vantage-wam`) depends on it and on `gymnasium`, `newton`, `warp-lang`, `h5py`, `pyarrow`,
`pandas`, `Pillow`, `opencv-python-headless`, `mujoco`, `psutil`, `numpy` and `scipy`; `torch` is an optional extra
(`pip install -e "vantage[torch]"`), and so is `hdf5plugin` for the LeWAM adapter (`pip install -e "vantage[lewam]"`; the dataset files are gzip-compressed and
need no plugin to read). You install Isaac Sim 6.0.1 yourself for rendering and video; the physics of the rigid tasks runs on the CPU.

## Layout

| folder | contents |
| --- | --- |
| `vantage/tasks` | the seven tasks, the strict grips (`strict_grip.py`) and the registry (`registry.py`) |
| `vantage/oracles` | closed-loop oracles of the Peg, BiPeg, PickAndPlace and NeedlePick tasks (the other oracles live next to their tasks) |
| `vantage/validation` | Rule C strict success, the causality meter, contact, penetration and camera-angle meters |
| `vantage/rendering` | look and framing helpers, task views, the grape skin and the headless Isaac Sim starter |
| `vantage/visuomotor` | the vision-only NeedleRings controller (OpenCV, NumPy, SciPy only) |
| `vantage/dataset` | the dataset: generator, randomizer, cameras, labels, assembler, loader, synthetic writer |
| `vantage/scripts` | command-line tools: episodes, recorders, GIFs, the visuomotor runner, dataset generation, assembly, validation and grids |
| `vantage/tests` | fast CPU tests; `test_episode_smoke.py` is opt-in (`VANTAGE_SLOW=1`) |
| `vantage/docs` | the guides below |
| `vantage/training`, `vantage/models` | placeholders: nothing is implemented yet |

## Guides

| guide | contents |
| --- | --- |
| [docs/tasks.md](docs/tasks.md) | the seven tasks, an honest status table, how to run and record each |
| [docs/oracles-and-validation.md](docs/oracles-and-validation.md) | the strict grip, Rule C, the causality meter, what each check does and does not show |
| [docs/visuomotor.md](docs/visuomotor.md) | the input contract and how to run the vision-only controller |
| [docs/dataset.md](docs/dataset.md) | the dataset: format, randomization, generating, loading, validating, measured status |
| [docs/extending.md](docs/extending.md) | adding a task, a check or a randomization factor |

## Quick start

```bash
python -m vantage episode --task peg --seed 0
```

```python
from vantage.tasks.registry import make_task

run = make_task('peg', seed=0)
obs = run.reset()
for step in range(run.max_steps):
    obs, reward, done, info = run.env.step(run.policy(obs))
    if run.finished(info) or done:
        break
print(info['is_success'])
run.env.close()
```

## Tests

```bash
python -m unittest discover -s vantage/tests -p "test_*.py"          # about 430 CPU tests, 2 minutes (the loader tests use torch); no simulator window, no GPU
VANTAGE_SLOW=1 python -m unittest discover -s vantage/tests -p test_episode_smoke.py      # one whole oracle episode per task (minutes)
VANTAGE_SLOW=1 python -m unittest vantage.tests.test_cli_tools                           # also records a short peg clip where Isaac Sim and a GPU exist
```

The default run covers the Rule C judgement and the task predicates on crafted inputs (`test_rule_c`, `test_task_predicates`), the phase
logic of the oracles on scripted stub observations (`test_oracle_phases`), the strict-grip gates, the meters, the rendering math, the
vision-only controller including a replay of a synthetic observation stream, and that every recorder and the visuomotor runner print their
`--help` and take the options the docs show (`test_cli_tools`); on this branch also the dataset camera, label, randomization, loader and validator
tests, the render helpers that need no Isaac Sim (`test_dataset_render`) and the optional LeWAM and `hdf5plugin` import (`test_optional_dependencies`). `VANTAGE_SLOW=1` adds the whole-episode smoke tests; with `VM_STREAM=<dir>` the
replay test also reads a stream recorded by `vm_run --record`. If `import torch` fails with an NCCL symbol error, run with `PYTHONNOUSERSITE=1`.

The whole-episode tests stay opt-in because the six CPU episodes together take about 5.5 minutes on one core each (rings alone about 3 minutes, BiPeg 1.5 minutes;
measured with two other jobs running) and GrapePeel needs a CUDA device on top.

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
`pandas`, `Pillow`, `opencv-python-headless`, `mujoco`, `psutil`, `hdf5plugin`, `numpy` and `scipy`; `torch` is an optional extra
(`pip install -e "vantage[torch]"`). You install Isaac Sim 6.0.1 yourself for rendering and video; the physics of the rigid tasks runs on the CPU.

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
python -m unittest discover -s vantage/tests -p "test_*.py"
VANTAGE_SLOW=1 python -m unittest discover -s vantage/tests -p test_episode_smoke.py
```

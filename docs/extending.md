# Extending: a new task, robot or test

## How a task is put together

A task has three parts: engine-independent semantics in `surgical_sim/tasks/` (goal, reward, oracle, action mapping; no simulator imports),
a Newton runtime in `surgical_sim/envs/` (scene, observation, stepping) and an entry in the registry in `surgical_sim/envs/__init__.py`.
Single-arm tasks derive from `surgical_sim.envs.psm.PsmEnv`, which builds the PSM, table, tray and needle scene, maps a 5-vector action to a
Cartesian tool target, steps physics 48 times (0.2 s) per action and returns `{observation, achieved_goal, desired_goal}`.

Class attributes you can override: `ASSET_SOURCE` (`'main'` or `'dev'`), `SCALING` (scene scale, 5), `WORKSPACE_LIMITS1`, `OBJECT_URDF`,
`TRAY_URDF`, `TRAY_POSITION`, `has_object` (adds the 12 object values to the observation), `max_episode_steps`, `block_gripper`, `lock_yaw`.
Hooks: `_configure_scene(builder)` (add bodies), `_sample_goal()` and `_sample_goal_callback()` (goal and per-episode setup),
`_before_step(action)` and `_step_callback()` (task logic around the physics steps, for example attachments),
`_is_success(achieved, desired)`, `compute_reward(achieved, desired, info)` and `get_oracle_action(obs)`.

## Example: a new reach task

```python
from surgical_sim.envs.psm import PsmEnv


class ReachAbove(PsmEnv):
    """NeedleReach with the goal 1 cm above the needle waypoint."""

    def _sample_goal(self):
        return self._waypoint_pose()[:3] + [0, 0, 0.01 * self.SCALING]


env = ReachAbove(seed=0)
obs = env.reset(seed=0)
for _ in range(env.max_episode_steps):
    obs, reward, done, info = env.step(env.get_oracle_action(obs))
    if info["is_success"]:
        break
env.close()
```

The oracle, reward and success test are inherited from `PsmEnv`. To change the success rule use the helpers in
`surgical_sim.tasks.contracts` (`success(achieved, desired, scale=5., threshold=.005, kind=...)`, `sparse_reward`).

## Register the task

Put the class in a module under `surgical_sim/envs/` (for example `reach_above.py`) and add an entry to the registry:

```python
# surgical_sim/envs/__init__.py
RUNTIMES['ReachAbove-v0'] = RuntimeSpec('reach_above:ReachAbove', experimental=True, max_episode_steps=50)
```

`make('ReachAbove-v0', allow_experimental=True)` and `gym.make('surgical_sim/ReachAbove-v0', allow_experimental=True)` (after
`register_gymnasium()`) then work. Use `DEV_RUNTIMES` and `source='dev'` for a Dev-revision task. Add a row to the table in
[tasks.md](tasks.md): `tests/test_docs_entry_points.py` fails if a registered id is missing from that table or the table lists an id that
does not exist.

## Add a robot or asset

Robots are SurRoL-style URDFs resolved relative to the pinned asset directory (`surgical_sim.assets.asset_root(source)`, filled by
`python -m scripts.fetch_surrol_assets`). `backends.newton_robot.NewtonRobot(kind, source, robot_urdf=..., scale=..., base_transform=...,
scene_builder=...)` loads a PSM or ECM URDF (`kind` is `'psm'` or `'ecm'`; joint names follow the SurRoL `psm_*` / `ecm_*` convention) and
steps it with `step()`; `robots.kinematics.UrdfKinematics(asset_path(urdf, source), scale=..., base_pose=...)` gives forward and inverse
kinematics for the same file. A task selects its robot with the `ROBOT_URDF` class attribute and its objects with `OBJECT_URDF`; a two-arm
task uses `robots.psm_pair.PsmPair`.

## Add a test

Tests are plain `unittest` files in `tests/` named `test_<subject>.py`; `scripts/check_cpu_tests.py` discovers them all. Keep them on the CPU
and give each a small, direct scenario, as in this test for the example task:

```python
import unittest
from surgical_sim.envs.psm import PsmEnv


class ReachAbove(PsmEnv):
    def _sample_goal(self):
        return self._waypoint_pose()[:3] + [0, 0, 0.01 * self.SCALING]


class ReachAboveTests(unittest.TestCase):
    def test_oracle_reaches_the_raised_goal(self):
        env = ReachAbove(seed=0)
        try:
            obs = env.reset(seed=0)
            for _ in range(env.max_episode_steps):
                obs, reward, done, info = env.step(env.get_oracle_action(obs))
                if info["is_success"]:
                    break
            self.assertTrue(info["is_success"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
```

Run one file with `python -m unittest discover -s tests -p "test_reach_above.py"` or everything with `scripts/check_cpu_tests.py`
(see [getting-started.md](getting-started.md)). Tests that call Warp kernels should set `wp.config.kernel_cache_dir` with
`surgical_sim.warp_cache.warp_cache_dir()` as the existing tests do, so parallel runs share one cache location.

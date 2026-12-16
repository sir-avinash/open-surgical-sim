# Extending vantage

## Add a task

1. **Environment.** Subclass an environment of `surgical_sim` (or one in `vantage.tasks`) in `vantage/tasks/<name>.py`. Keep physics, assets
   and the success predicate of the parent unless the point of the variant is to change them; document what you changed in the module
   docstring. Use only public names of `surgical_sim` (the dependency test enforces this).
2. **Oracle.** A callable `policy(env, obs) -> action` in `vantage/oracles/`, or a `get_oracle_action(obs)` method on the environment.
   Success is never computed in the oracle: the environment's `info['is_success']` is the judge.
3. **Strict grip (rigid grasping tasks).** Wrap the weld with `vantage.tasks.strict_grip.StrictGripWeld` so that it forms and drops on both
   jaws' strict contact, and add a branch in `vantage.validation.rigid_strict.build` so Rule C and the causality meter apply.
4. **Register.** Add the name to `vantage.tasks.registry` (`TASK_NAMES`, `TITLES`, `CAUSALITY`, `MAX_STEPS`, `make_task`). State honestly in
   `CAUSALITY` what holds the object; do not call a weld-assisted or scripted mechanism a friction grip.
5. **Tests.** Put pure geometry and predicate logic in fast tests next to `vantage/tests/test_needle_rings.py`; add one oracle episode to
   `test_episode_smoke.py` (slow, opt-in).

## Add a validation check

Checks that need only stored data belong in `vantage/validation` and should take arrays, not an environment, so that they can be tested
on constructed inputs as `test_meters.py` does. Checks that need a live environment hook `robot.step` (see `ContactMeter.hook` and
`causality_meter.Meter`) and must read engine state, never the oracle's.

## Rules the test suite enforces

* `surgical_sim` never imports `vantage`; `vantage` imports only public names of `surgical_sim` (`test_dependency_direction.py`).
* The controller package imports only NumPy, SciPy and OpenCV and runs in the sandbox.
* Every public name the docs mention exists (`test_docs_entry_points.py`).

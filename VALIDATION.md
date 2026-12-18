# Testing

`scripts/check_cpu_tests.py` runs the CPU test suite (`tests/`) after checking that the pinned sequence dependencies are installed. It
covers the physics backends and constraint solvers, robot kinematics, task contracts and replay drivers, camera/view adapters, MPM
soft-body arithmetic, the learning stack (agents, replay, checkpoints, MPI ordering, sequence models) and the studio server and rig.

- Run one test file with `python -m unittest discover -s tests -p "test_<name>.py"`.
- Many tests step physical scenes and are slow; running one process per test file in parallel is much faster.
- Tests that require a CUDA device skip themselves on CPU-only machines.
- Isaac Sim itself (rendering, keyboard delivery, video capture) is not exercised by the suite.

The ports are independent implementations. Their numerical agreement with SurRoL and Bullet is checked outside this repository.

## Readiness levels

Reports about this simulator use the three readiness levels of NVIDIA's
[i4h-workflow-validate](https://github.com/isaac-for-healthcare/i4h-workflows/blob/v0.10.0/skills/i4h-workflow-validate/SKILL.md)
skill (Apache-2.0). "Validated" is never reported without saying which level was reached. What the public tests assert for each:

| Level | Meaning here | Covered by the public suite |
| --- | --- | --- |
| Resolved | Modules, task ids, CLI commands and documented entry points exist and import. | Yes: the task registry, factory and catalogue tests and `tests/test_docs_entry_points.py`. |
| Launchable | A task's Newton scene builds and steps, and its robots, bodies and attachments respond. | Yes, on CPU for the physics scenes. Isaac Sim itself (rendering, viewer, video capture) is not started by the suite. |
| Rollout-validated | Whole episodes run to completion and their results and recordings are inspected. | Not by the default suite, which checks short stepped sequences (attachment, release, reset, replay and evaluation harnesses) and not task success rates. The opt-in `VANTAGE_SLOW=1` tests (`vantage/tests/test_episode_smoke.py`) run one seed-0 oracle episode per vantage task and assert success: Rollout-validated for those tasks and that seed only. |

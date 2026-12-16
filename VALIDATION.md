# Testing

`scripts/check_cpu_tests.py` runs the CPU test suite (`tests/`) after checking that the pinned sequence dependencies are installed. It
covers the physics backends and constraint solvers, robot kinematics, task contracts and replay drivers, camera/view adapters, MPM
soft-body arithmetic, the learning stack (agents, replay, checkpoints, MPI ordering, sequence models) and the studio server and rig.

- Run one test file with `python -m unittest discover -s tests -p "test_<name>.py"`.
- Many tests step physical scenes and are slow; running one process per test file in parallel is much faster.
- Tests that require a CUDA device skip themselves on CPU-only machines.
- Isaac Sim itself (rendering, keyboard delivery, video capture) is not exercised by the suite.

The ports are independent implementations. Their numerical agreement with SurRoL and Bullet is checked outside this repository.

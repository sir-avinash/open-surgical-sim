# Learning

`surgical_sim.learning` provides state-based agents, hindsight replay, demonstration collection, checkpointing, MPI training and
goal-conditioned sequence models. The code is adapted from SurRoL (MIT); file-level provenance is in
`surgical_sim/learning/provenance.json` and `surgical_sim/learning/sequence/provenance.json`, and the licence texts are in `licenses/`.
It is a source-code port, so it keeps the source's numerical behaviour (for example, critics ignore replay `dones` in bootstrapped targets).

Agents: BC, DDPG, DDPGBC, DEX, SAC, SQIL, AWAC, AMP, CoL, RLPD and RLIF (`surgical_sim.learning.make_agent(name, env, ...)`; their
configuration files are in `surgical_sim/learning/configs/`). Install the `learning` extra (Torch, PyYAML). Use the launcher
`scripts/run_surrol.sh` with `SIM_MODULE=<script>` so the NCCL library is preloaded (see [getting-started.md](getting-started.md)).
The commands below use CPU; the examples write to `runs/` (git-ignored).

## Train a state-based agent: `scripts/train_surrol.py`

```bash
SIM_MODULE=scripts.train_surrol bash scripts/run_surrol.sh \
  --agent BC --episodes 2 --demo-episodes 3 --update-epoch 50 --batch-size 32 --output runs/bc-training
```

The script collects oracle demonstrations, trains the agent for the requested episodes, evaluates the final agent, and writes:

- `runs/bc-training/demonstrations.npz` (numeric demonstrations plus JSON metadata, loadable with `allow_pickle=False`),
- `runs/bc-training/report.json` (task, algorithm, source configuration, demonstrations, per-episode training records, evaluation),
- `runs/bc-training/checkpoint/` (`agent.pt`, `replay.npz`, `demos.npz`: networks, optimisers, normalisers, replay, counters and RNG state).

The console shows one `TRAINING_EPISODE {...}` line per episode and a `TRAINING_EVALUATION {...}` line.

Useful options: `--task` (default `NeedleReach-v0`), `--source {main,dev}` and `--experimental` select the task (any registered goal task;
`ActiveTrack-v0` is rejected because it is not a goal task), `--device cuda:0` moves learning to the GPU (Newton stays on the CPU),
`--demonstrations FILE` reuses saved demonstrations, `--offline-steps N` shortens the offline pretraining of AWAC and CoL. Network widths,
learning rates and update counts come from the configuration files; the default demonstration and episode counts are a small entry point.

Resume from a checkpoint (same agent and task) with a new output directory:

```bash
SIM_MODULE=scripts.train_surrol bash scripts/run_surrol.sh --agent BC --episodes 1 --update-epoch 50 --batch-size 32 \
  --demonstrations runs/bc-training/demonstrations.npz --resume runs/bc-training/checkpoint --output runs/bc-continued
```

## Evaluate and replay

```bash
SIM_MODULE=scripts.evaluate_surrol bash scripts/run_surrol.sh --checkpoint runs/bc-training/checkpoint/agent.pt \
  --task NeedleReach-v0 --source main --seeds 10000 10001 --output runs/eval.json --episodes-output runs/eval-episodes.npz
SIM_MODULE=scripts.replay_evaluation bash scripts/run_surrol.sh --episodes runs/eval-episodes.npz --output runs/replay.json
```

`evaluate_surrol` rolls the saved agent out on explicit seeds and reports success per seed (`--video-dir` records Isaac videos). `replay_evaluation`
replays the saved actions and checks that the task observations reproduce them (`--atol` sets the tolerance).

## Distributed (MPI) training: `scripts/train_surrol_mpi.py`

Install the `learning-mpi` extra (and an MPI runtime). Workers collect and evaluate on separate environments; rank zero updates the agent and
broadcasts the networks. All workers must read the same demonstration file.

```bash
SIM_MODULE=scripts.train_surrol_mpi OMP_NUM_THREADS=1 mpiexec -n 2 bash scripts/run_surrol.sh \
  --agent BC --rounds 2 --update-epoch 1 --batch-size 16 --eval-every 1 --eval-episodes 1 \
  --demonstrations runs/bc-training/demonstrations.npz --output runs/mpi-training
```

`--rounds` counts collection rounds per worker and `--eval-every 0` disables evaluation. Only rank zero writes the report and `rank0-agent.pt`
(inference only). A collective `checkpoint/` directory holds every rank's state: resume with `--resume runs/mpi-training/checkpoint`, the same
worker count and a new output directory. Saving never overwrites an existing checkpoint, and loading checks identity, worker count, rank mapping
and file checksums on every worker before restoring any of them.

## Sequence (decision-transformer) models: `scripts/train_surrol_sequence.py`

Install the `learning-sequence` extra (Transformers 4.40.2, tokenizers 0.19.1). `surgical_sim.learning.sequence` contains the goal-conditioned
decision transformer with its GPT-2 backbone (Apache-2.0 notice in `licenses/`), numerical sequence datasets, the action and multi-objective
trainers, policy rollouts on Newton and inference bundles.

```bash
SIM_MODULE=scripts.train_surrol_sequence OMP_NUM_THREADS=1 bash scripts/run_surrol.sh \
  --demonstrations runs/bc-training/demonstrations.npz --output runs/sequence-training \
  --iterations 1 --dataset-repeats 1 --batch-size 8 --context-length 50 \
  --hidden-size 32 --layers 1 --heads 2 --inner-size 64 --dropout 0 --multi-objective --random-mask --seed 17 --eval-episodes 0
```

This writes `policy.pt` (portable inference bundle with normalisation), `training.pt` (training checkpoint: weights, optimiser, scheduler,
diagnostics, RNG state) and `report.json`. Defaults (128 hidden units, 8 layers, 4 heads, inner size 512) follow the SurRoL Dev experiment;
omit `--multi-objective` for the action-only loss, `--no-relabel` disables hindsight augmentation, and `--eval-episodes N` rolls the policy out
on Newton afterwards (an untrained policy can produce actions the arm cannot reach, which stops the rollout with an IK error).

Continue training with `--resume runs/sequence-training/training.pt`, a new `--output`, and the same data, seed and settings (`--iterations`
then counts additional iterations). Evaluate a bundle with:

```bash
SIM_MODULE=scripts.evaluate_surrol_sequence bash scripts/run_surrol.sh --policy runs/sequence-training/policy.pt \
  --task NeedleReach-v0 --source main --seeds 10000 --output runs/seq-eval.json
```

`scripts/pretrain_surrol_sequence.py` trains one shared GPT backbone across demonstration files of at least two tasks
(`--demonstrations A.npz B.npz --output DIR`).

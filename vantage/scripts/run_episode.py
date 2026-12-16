"""Run the scripted oracle of one shipped task on the CPU (no rendering) and print a JSON summary.

  python -m vantage episode --task peg --seed 0
  python -m vantage episode --task rings --seed 0 --target-ring random
  python -m vantage episode --task bipeg --seeds 0-3 --strict --out result.json

Tasks: peg, bipeg, needlepick, regrasp, pickplace, rings, grape (GrapePeel needs a CUDA device for its soft-body solver).
Without --strict, `success` is the task's own predicate. With --strict, peg, bipeg and pickplace run the Rule C protocol of
`vantage.validation.rigid_strict` (the episode continues after the release and retreat and is judged on the last four actions, with the
causality meter) and the summary carries `success_strict`. Videos: see the `record_*` scripts and vantage/docs/tasks.md.
"""
import argparse
import json
import os
import sys
import tempfile

os.environ.setdefault('OMP_NUM_THREADS', '1')


def main(argv=None):
    from vantage.scripts._common import parse_seeds
    from vantage.tasks.registry import TASK_NAMES, RIGID_STRICT, run_task
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', required=True, choices=TASK_NAMES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', help="seed list such as '0-3,7' (overrides --seed)")
    ap.add_argument('--strict', action='store_true', help='Rule C strict success for peg, bipeg, pickplace')
    ap.add_argument('--cap', type=float, default=10., help='weld force cap of the strict grip (peg, bipeg, pickplace)')
    ap.add_argument('--target-ring', default=None, help="rings only: a ring id (7-12) or 'random'")
    ap.add_argument('--out', help='write the summaries to this JSON file')
    a = ap.parse_args(argv)
    seeds = parse_seeds(a.seeds) if a.seeds else [a.seed]
    target = a.target_ring
    if target not in (None, 'random'):
        target = int(target)
    results = []
    for seed in seeds:
        if a.strict and a.task in RIGID_STRICT:
            from vantage.validation import rigid_strict
            with tempfile.TemporaryDirectory() as scratch:
                rec = rigid_strict.run_episode(a.task, seed, 'strict', a.cap, scratch, 'episode')
            res = dict(task=a.task, seed=seed, success=bool(rec.get('success_env_last')), success_strict=bool(rec['success_strict']),
                       steps=rec['steps'], drop=rec['drop'], uncaused_ticks=rec['uncaused_ticks'], meter_pass=rec['meter_pass'], seconds=rec['seconds'])
        else:
            res = run_task(a.task, seed, strict=True, cap=a.cap, **({'target_ring': target} if a.task == 'rings' else {}))
        print(json.dumps(res), flush=True)
        results.append(res)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(results, fh, indent=1)
    return 0 if all(r.get('success_strict', r['success']) for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())

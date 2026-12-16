"""Write a small synthetic dataset (analytic tool kinematics, gradient images with per-frame signatures) without physics or rendering.

  python -m vantage synthetic [--out DIR] [--episodes 10] [--seed 0] [--no-decompress]

The result has the same files as a real dataset (`{task}.h5`, `{task}_eval.h5`, `index.parquet`, `splits.json`, `decomp/`) and is what the
loader tests and `python -m vantage validate --synthetic` run against. `--out` defaults to `$VANTAGE_DATA_ROOT/synthetic` (`./data/synthetic`). Two tasks: SynthOne (1 tool, 4 cameras) and SynthTwo (2 tools, 10 cameras).
"""
import argparse
import os
import sys
import tempfile


def main(argv=None):
    from vantage.dataset import assemble, synthetic
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='output directory (default: $VANTAGE_DATA_ROOT/synthetic, ./data/synthetic)')
    ap.add_argument('--episodes', type=int, default=10, help='at least 9 so that the split has test episodes')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-decompress', action='store_true')
    ap.add_argument('--keep-episodes', help='also keep the per-episode npz files in this directory')
    a = ap.parse_args(argv)
    from vantage.dataset import config as C
    a.out = a.out or C.data_path('synthetic')
    eps = a.keep_episodes or tempfile.mkdtemp(prefix='vantage-synthetic-')
    dirs = synthetic.write_synthetic_dataset(eps, n_eps=a.episodes, seed=a.seed)
    summary = assemble.assemble_dataset(dirs, a.out, do_decompress=not a.no_decompress)
    for task, rec in summary.items():
        print(task, {k: v for k, v in rec.items() if k in ('h5', 'n_frames', 'K')})
    print('wrote', os.path.abspath(a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())

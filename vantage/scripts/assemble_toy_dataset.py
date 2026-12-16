"""Assemble per-episode npz files (generator output) into the dataset (h5 + index + splits + decompressed copy).

  python -m vantage assemble [--out DIR] --task peg=/path/to/eps_dir [--task NAME=DIR ...] [--no-decompress] [--decomp-dir DIR]
  python -m vantage assemble --out DIR --index-only        # re-derive index.parquet/splits.json from existing h5s

`--out` defaults to `$VANTAGE_DATA_ROOT/ds` (`./data/ds`); without `--task`, every directory under `$VANTAGE_DATA_ROOT/raw/episodes` is a task.
Refuses to overwrite existing outputs (unless --overwrite). Needs numpy, h5py and pandas only.
"""
import argparse
import os
import sys


def main(argv=None):
    from vantage.dataset import assemble as asm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='dataset directory (default: $VANTAGE_DATA_ROOT/ds, ./data/ds)')
    ap.add_argument('--task', action='append', default=[], metavar='NAME=DIR')
    ap.add_argument('--no-decompress', action='store_true')
    ap.add_argument('--decomp-dir')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--index-only', action='store_true')
    a = ap.parse_args(argv)
    from vantage.dataset import config as C
    a.out = a.out or C.data_path('ds')
    if a.index_only:
        print(asm.rebuild_index(a.out))
        return 0
    task_dirs = dict(t.split('=', 1) for t in a.task)
    if not task_dirs:                      # default: every task directory the generator wrote under $VANTAGE_DATA_ROOT/raw/episodes
        root = C.data_path('raw', 'episodes')
        task_dirs = {d: os.path.join(root, d) for d in sorted(os.listdir(root))} if os.path.isdir(root) else {}
    if not task_dirs:
        ap.error('give at least one --task NAME=DIR (or generate first: episodes are looked up under $VANTAGE_DATA_ROOT/raw/episodes)')
    summary = asm.assemble_dataset(task_dirs, a.out, do_decompress=not a.no_decompress, decomp_dir=a.decomp_dir, overwrite=a.overwrite)
    for t, r in summary.items():
        print(t, {k: v for k, v in r.items() if k != 'heldout_descriptors'})
    return 0


if __name__ == '__main__':
    sys.exit(main())

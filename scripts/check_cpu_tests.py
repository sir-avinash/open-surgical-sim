"""Run the CPU test suite after checking its optional sequence dependencies."""
import argparse
import importlib.metadata
import json
import os
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern', default='test*.py', help='unittest filename pattern')
    args = parser.parse_args()
    versions = {}
    problems = []
    for package, expected in [('transformers', '4.40.2'), ('tokenizers', '0.19.1')]:
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        versions[package] = actual
        if actual != expected:
            problems.append(f'{package}=={expected} required; found {actual or "not installed"}')
    if problems:
        print('CPU suite preflight failed: ' + '; '.join(problems), file=sys.stderr)
        print('Install the learning-sequence extra, or expose its pinned dependency directory '
              'through PYTHONPATH. No tests were started.', file=sys.stderr)
        return 2
    # Set before discovery imports Warp/Torch. This entry point never requests
    # GPU test variants, even if the caller's environment selected one earlier.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['SURGICAL_LEARNING_TEST_DEVICE'] = 'cpu'
    os.environ['SURGICAL_MPM_TEST_DEVICE'] = 'cpu'
    suite = unittest.defaultTestLoader.discover('tests', pattern=args.pattern)
    if suite.countTestCases() == 0:
        print('No tests matched the requested pattern.', file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({'passed': result.wasSuccessful(), 'full_goal_complete': False,
                      'tests_run': result.testsRun, 'failures': len(result.failures),
                      'errors': len(result.errors), 'skipped': len(result.skipped),
                      'sequence_dependencies': versions}), flush=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())

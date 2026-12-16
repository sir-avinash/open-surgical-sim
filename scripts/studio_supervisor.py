"""Keep the teleoperation studio running and restart it whenever its source changes.

    python scripts/studio_supervisor.py --port 7860

Watches surgical_sim/**.py, the studio's static viewer files and scripts/run_studio.py. A change must stay
quiet for --settle seconds before the restart, so a multi-file edit restarts once. If the server exits (for
example while a file is half-edited) it is retried after --backoff seconds and on the next change.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WATCH = [ROOT / 'surgical_sim', ROOT / 'scripts' / 'run_studio.py']
SUFFIXES = {'.py', '.js', '.css', '.html'}


def signature():
    state = []
    for base in WATCH:
        paths = [base] if base.is_file() else base.rglob('*')
        for path in paths:
            if path.suffix in SUFFIXES and '__pycache__' not in path.parts and not path.parts[-2] == 'vendor':
                try:
                    stat = path.stat()
                except OSError:
                    continue
                state.append((str(path), stat.st_mtime_ns, stat.st_size))
    return hash(tuple(sorted(state)))


def launch(port, extra, log):
    env = {**os.environ, 'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', '2')}
    handle = open(log, 'ab', buffering=0)
    handle.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} starting studio on port {port} ===\n'.encode())
    return subprocess.Popen(['bash', str(ROOT / 'scripts/run_studio.sh'), '--port', str(port), *extra], cwd=ROOT, env=env,
                            stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--poll', type=float, default=1.5)
    parser.add_argument('--settle', type=float, default=4.0, help='seconds without edits before restarting')
    parser.add_argument('--backoff', type=float, default=8.0)
    parser.add_argument('--log', default=str(ROOT / 'runs/studio/server.log'))
    parser.add_argument('extra', nargs='*', help='arguments forwarded to run_studio.py')
    args = parser.parse_args()
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    process, seen, pending_since, died_at = None, None, None, 0.
    running = True

    def finish(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, finish)
    signal.signal(signal.SIGINT, finish)
    try:
        while running:
            current = signature()
            if process is None or process.poll() is not None:
                if process is not None and not died_at:
                    died_at = time.time()
                if process is None or time.time() - died_at > args.backoff or current != seen:
                    process, seen, pending_since, died_at = launch(args.port, args.extra, args.log), current, None, 0.
            elif current != seen:
                pending_since = pending_since or time.time()
                if time.time() - pending_since >= args.settle:
                    stop(process)
                    process, seen, pending_since = launch(args.port, args.extra, args.log), signature(), None
            else:
                pending_since = None
            time.sleep(args.poll)
    finally:
        stop(process)


if __name__ == '__main__':
    main()

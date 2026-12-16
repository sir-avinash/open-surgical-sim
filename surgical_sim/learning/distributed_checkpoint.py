"""Collective, episode-boundary MPI checkpoints on a shared filesystem.

Every rank must call save/load. A manifest is published only after all rank
files are complete. Worker count and rank assignment must remain unchanged.
"""
import hashlib
import json
from pathlib import Path
import tempfile
from .training import TrainingSession

FORMAT = 'surgical-sim-distributed-v1'
FILES = ('agent.pt', 'replay.npz', 'demos.npz')


def _collect_errors(session, error):
    errors = session.comm.allgather(error)
    if any(errors):
        raise RuntimeError('Distributed checkpoint failed: ' + '; '.join(
            f'rank {rank}: {message}' for rank, message in enumerate(errors) if message))


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_distributed(session, directory):
    directory = Path(directory).resolve()
    staging = None
    error = None
    if session.rank == 0:
        try:
            if directory.exists():
                raise FileExistsError('Use a new checkpoint directory: ' + str(directory))
            directory.parent.mkdir(parents=True, exist_ok=True)
            staging = tempfile.mkdtemp(prefix=directory.name + '.partial-', dir=directory.parent)
        except Exception as exception:
            error = str(exception)
    _collect_errors(session, error)
    staging = Path(session.comm.bcast(staging, root=0))
    row = None
    try:
        rank_dir = staging / f'rank-{session.rank}'
        TrainingSession.save(session, rank_dir)
        row = {'rank': session.rank, 'rounds': session.rounds, 'steps': session.steps,
               'episodes': session.episodes,
               'files': {name: _digest(rank_dir / name) for name in FILES}}
    except Exception as exception:
        error = str(exception)
    _collect_errors(session, error)
    rows = session.comm.gather(row, root=0)
    if session.rank == 0:
        try:
            if len({r['rounds'] for r in rows}) != 1:
                raise ValueError('Ranks are at different collection rounds')
            manifest = {'format': FORMAT, 'workers': session.workers, 'ranks': rows,
                        'environment': session.environment_identity}
            (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            if directory.exists():
                raise FileExistsError(str(directory))
            staging.rename(directory)
        except Exception as exception:
            error = str(exception)
    _collect_errors(session, error)
    return directory


def load_distributed(session, directory):
    directory = Path(directory).resolve()
    error = None
    row = None
    rank_dir = directory / f'rank-{session.rank}'
    try:
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['format'] != FORMAT or manifest['workers'] != session.workers:
            raise ValueError('Checkpoint format or worker count differs')
        if manifest['environment'] != session.environment_identity:
            raise ValueError('Checkpoint environment identity differs')
        rows = manifest['ranks']
        if len(rows) != session.workers or [r['rank'] for r in rows] != list(range(session.workers)):
            raise ValueError('Checkpoint rank mapping differs')
        if len({r['rounds'] for r in rows}) != 1:
            raise ValueError('Checkpoint rounds differ between ranks')
        row = rows[session.rank]
        if not isinstance(row['rounds'], int) or row['rounds'] < 0:
            raise ValueError('Invalid collection round')
        for name in FILES:
            if _digest(rank_dir / name) != row['files'][name]:
                raise ValueError('Checkpoint file checksum differs: ' + name)
        state = TrainingSession.load(session, rank_dir, validate_only=True)
        if state['step'] != row['steps'] or state['metadata']['episodes'] != row['episodes']:
            raise ValueError('Checkpoint counters differ')
    except Exception as exception:
        error = str(exception)
    # No agent, replay or RNG mutation until every rank passes preflight.
    _collect_errors(session, error)
    try:
        state = TrainingSession.load(session, rank_dir)
        session.rounds = row['rounds']
    except Exception as exception:
        error = str(exception)
    _collect_errors(session, error)
    return state

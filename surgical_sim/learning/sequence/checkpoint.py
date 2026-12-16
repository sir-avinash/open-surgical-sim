"""CPU sequence-training continuation at complete iteration boundaries."""
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import numpy as np
import torch

FORMAT = 'surgical-sim-sequence-training-v1'


def dataset_digest(dataset):
    """Identify actual relabelled examples, not just their input file."""
    digest = hashlib.sha256()
    for record in dataset.data:
        for key in sorted(record):
            value = np.ascontiguousarray(record[key])
            if value.dtype.hasobject:
                raise ValueError('Dataset checkpoint identity requires numeric values')
            digest.update(json.dumps([key, value.dtype.str, value.shape]).encode())
            digest.update(value.tobytes())
    for value in dataset.pop_normalization_parameters():
        value = np.ascontiguousarray(value)
        digest.update(json.dumps([value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _contract(trainer):
    if any(parameter.device.type != 'cpu' for parameter in trainer.model.parameters()):
        raise ValueError('Sequence training checkpoints currently support CPU only')
    loader = trainer.data_loader
    loader_contract = {'type': type(loader).__name__}
    if isinstance(loader, torch.utils.data.DataLoader):
        if loader.num_workers != 0 or loader.generator is not None or getattr(loader.sampler, 'generator', None) is not None:
            raise ValueError('Checkpoint requires a single-process loader using the global RNG')
        if type(loader.sampler) not in (torch.utils.data.RandomSampler, torch.utils.data.SequentialSampler):
            raise ValueError('Custom sampler continuation is not supported')
        loader_contract.update(batch_size=loader.batch_size, drop_last=loader.drop_last,
                               sampler=type(loader.sampler).__name__)
    return {'trainer': type(trainer).__name__, 'optimizer': type(trainer.optimizer).__name__,
            'data_loader': loader_contract,
            'scheduler': type(trainer.scheduler).__name__,
            'random_mask_reconstruction': getattr(trainer, 'random_mask_reconstruction', False),
            'multi_gpu': getattr(trainer, 'multi_gpu', False)}


def save_training(path, trainer, *, iteration, identity):
    if not isinstance(iteration, int) or iteration < 0:
        raise ValueError('Invalid completed iteration count')
    rng = np.random.get_state()
    payload = {'format': FORMAT, 'contract': _contract(trainer),
        'identity': json.loads(json.dumps(identity)), 'iteration': iteration,
        'model': trainer.model.state_dict(), 'optimizer': trainer.optimizer.state_dict(),
        'scheduler': None if trainer.scheduler is None else trainer.scheduler.state_dict(),
        'diagnostics': dict(trainer.diagnostics), 'torch_rng': torch.get_rng_state(),
        'python_rng': random.getstate(),
        'numpy_rng': {'kind': rng[0], 'keys': torch.from_numpy(rng[1].astype(np.int64)),
            'position': rng[2], 'has_gauss': rng[3], 'cached_gaussian': rng[4]}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.partial-', dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_training(path, trainer, *, expected_identity):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') != FORMAT or state.get('contract') != _contract(trainer):
        raise ValueError('Sequence checkpoint format or trainer contract differs')
    if state.get('identity') != json.loads(json.dumps(expected_identity)):
        raise ValueError('Sequence checkpoint task, data or configuration differs')
    if not isinstance(state['iteration'], int) or state['iteration'] < 0:
        raise ValueError('Invalid checkpoint iteration count')
    current = trainer.model.state_dict()
    if current.keys() != state['model'].keys() or any(
            current[key].shape != value.shape or current[key].dtype != value.dtype
            for key, value in state['model'].items()):
        raise ValueError('Sequence checkpoint model structure differs')
    trainer.model.load_state_dict(state['model'], strict=True)
    trainer.optimizer.load_state_dict(state['optimizer'])
    if trainer.scheduler is not None:
        trainer.scheduler.load_state_dict(state['scheduler'])
    trainer.diagnostics = dict(state['diagnostics'])
    rng = state['numpy_rng']
    np.random.set_state((rng['kind'], rng['keys'].numpy().astype(np.uint32),
                        rng['position'], rng['has_gauss'], rng['cached_gaussian']))
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    return state['iteration']

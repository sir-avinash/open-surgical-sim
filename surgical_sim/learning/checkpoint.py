"""Portable numeric checkpoints with optimizer, normalization and RNG state."""
from pathlib import Path
import numpy as np
import torch

FORMAT='surgical-sim-learning-v1'
NORMALIZER_FIELDS=('total_sum','total_sumsq','total_count','mean','std')


def save_checkpoint(path,agent,*,step=0,metadata=None):
    rng=np.random.get_state()
    state={'format':FORMAT,'algorithm':type(agent).__name__,'config':dict(agent.source_config),
        'env_params':dict(agent.env_params),'step':int(step),'metadata':metadata or {},
        'state_dict':agent.state_dict(),
        'optimizers':{name:value.state_dict() for name,value in vars(agent).items() if isinstance(value,torch.optim.Optimizer)},
        'normalizers':{name:{field:torch.from_numpy(getattr(getattr(agent,name),field).copy()) for field in NORMALIZER_FIELDS}
            for name in ('o_norm','g_norm')},
        'numpy_rng':{'kind':rng[0],'keys':torch.from_numpy(rng[1].astype(np.int64)),
            'position':rng[2],'has_gauss':rng[3],'cached_gaussian':rng[4]},
        'torch_rng':torch.get_rng_state(),
        'offline_updated':getattr(agent,'offline_updated',None),
        'log_alpha':agent.log_alpha.detach().clone() if hasattr(agent,'log_alpha') else None}
    state['config']['sampler']=dict(state['config']['sampler'])
    if str(agent.device).startswith('cuda'):state['cuda_rng']=torch.cuda.get_rng_state_all()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(state,path)


def load_checkpoint(path,agent,*,restore_rng=True,expected_environment=None,validate_only=False):
    state=torch.load(path,map_location=agent.device,weights_only=True)
    if state.get('format')!=FORMAT or state.get('algorithm')!=type(agent).__name__:
        raise ValueError('Checkpoint format/algorithm mismatch')
    if expected_environment is not None and state.get('metadata',{}).get('environment')!=expected_environment:
        raise ValueError('Checkpoint environment identity does not match')
    if state['env_params']!=agent.env_params:raise ValueError('Checkpoint environment dimensions do not match')
    config=dict(agent.source_config);stored=dict(state['config'])
    # Checkpoints may move between devices without changing update semantics.
    config.pop('device');stored.pop('device')
    if config!=stored:raise ValueError('Checkpoint configuration does not match')
    if validate_only:return {'step':state['step'],'metadata':state['metadata']}
    agent.load_state_dict(state['state_dict'])
    for name,values in state['normalizers'].items():
        for field,value in values.items():setattr(getattr(agent,name),field,value.cpu().numpy().copy())
    if state['log_alpha'] is not None:
        with torch.no_grad():agent.log_alpha.copy_(state['log_alpha'])
    for name,values in state['optimizers'].items():getattr(agent,name).load_state_dict(values)
    if state['offline_updated'] is not None:agent.offline_updated=state['offline_updated']
    if restore_rng:
        r=state['numpy_rng']
        np.random.set_state((r['kind'],r['keys'].cpu().numpy().astype(np.uint32),r['position'],r['has_gauss'],r['cached_gaussian']))
        torch.set_rng_state(state['torch_rng'].cpu())
        if 'cuda_rng' in state and str(agent.device).startswith('cuda'):
            torch.cuda.set_rng_state_all([r.cpu() for r in state['cuda_rng']])
    return {'step':state['step'],'metadata':state['metadata']}


def factory_configuration(state):
    """Resolve a declared numerical adapter without weakening algorithm checks."""
    if state.get('format') != FORMAT:
        raise ValueError('Unsupported checkpoint format')
    config=dict(state['config'])
    config.pop('device')
    name=config.pop('name')
    adapted=name=='AWAC' and 'awac_log_prob_epsilon' in config
    expected='InteriorLikelihoodAWAC' if adapted else name
    if state.get('algorithm') != expected:
        raise ValueError('Checkpoint algorithm/configuration mismatch')
    return name,config

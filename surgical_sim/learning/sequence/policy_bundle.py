"""Portable inference bundles; not sequence-training resume checkpoints."""
import json
from pathlib import Path
import numpy as np
import torch
from .goal_conditioned import GoalConditionedDecisionTransformer

FORMAT='surgical-sim-sequence-policy-v1'


def normalization_arrays(values,state_dim,goal_dim):
    if len(values)!=4:raise ValueError('Expected observation mean/std and goal mean/std')
    arrays=tuple(np.asarray(value) for value in values)
    for index,(value,size) in enumerate(zip(arrays,(state_dim,state_dim,goal_dim,goal_dim))):
        if value.shape!=(size,) or not np.issubdtype(value.dtype,np.floating) or not np.isfinite(value).all():
            raise ValueError('Invalid normalization statistics')
        if index in (1,3) and not (value>0).all():raise ValueError('Normalization standard deviations must be positive')
    return arrays


def save_policy(path,model,normalization,*,metadata=None):
    """Save canonical float32 source architecture, weights and normalization.

    Custom module substitutions are rejected when their structure differs from
    the source model. Construction checks preserve the caller's CPU RNG state.
    Optimizer, dataset, scheduler and RNG continuation are not exported.
    """
    if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Only source float32 models are supported')
    head=model.predict_action
    if not isinstance(head,torch.nn.Sequential) or len(head) not in (1,2) or not isinstance(head[0],torch.nn.Linear):
        raise ValueError('Expected source action head')
    if len(head)==2 and not isinstance(head[1],torch.nn.Tanh):raise ValueError('Expected optional source tanh head')
    kwargs=model.transformer.config.to_dict()
    kwargs.pop('vocab_size',None);kwargs.pop('n_embd',None)
    kwargs.update(state_dim=model.state_dim,goal_dim=model.goal_dim,act_dim=model.act_dim,
        hidden_size=model.hidden_size,max_length=model.max_length,max_ep_len=model.embed_timestep.num_embeddings,
        action_tanh=len(head)==2)
    kwargs=json.loads(json.dumps(kwargs))
    with torch.random.fork_rng(devices=[]):candidate=GoalConditionedDecisionTransformer(**kwargs)
    if {name:type(module) for name,module in model.named_modules()}!={name:type(module) for name,module in candidate.named_modules()}:
        raise ValueError('Custom model structure cannot be reconstructed from this bundle')
    candidate.load_state_dict(model.state_dict(),strict=True)
    arrays=normalization_arrays(normalization,model.state_dim,model.goal_dim)
    payload={'format':FORMAT,'scope':'inference only; no training resume','model_kwargs':kwargs,
        'state_dict':{name:value.detach().cpu().clone() for name,value in model.state_dict().items()},
        'normalization':[torch.from_numpy(value.copy()) for value in arrays],
        'metadata':json.loads(json.dumps(metadata or {}))}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,path)


def load_policy(path,*,device='cpu'):
    """Return an evaluation-mode model, four normalization arrays and metadata."""
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!=FORMAT:raise ValueError('Unsupported sequence-policy format')
    kwargs=payload['model_kwargs']
    normalization=normalization_arrays([value.numpy().copy() for value in payload['normalization']],kwargs['state_dim'],kwargs['goal_dim'])
    with torch.random.fork_rng(devices=[]):model=GoalConditionedDecisionTransformer(**kwargs)
    model.load_state_dict(payload['state_dict'],strict=True)
    model.to(device=device);model.eval()
    return model,normalization,payload['metadata']

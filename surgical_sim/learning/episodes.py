"""Numerical episode interchange and source-shaped goal-task collection."""
import json
from pathlib import Path
import numpy as np
from .utils import AttrDict
from .replay_cache import ReplayCache
from surgical_sim.tasks.oracle import oracle_action

KEYS=('obs','ag','g','actions','dones')


def validate_episodes(batch):
    arrays=AttrDict({key:np.asarray(batch[key]) for key in KEYS})
    if any(a.ndim!=3 or (not np.issubdtype(a.dtype,np.number) and a.dtype!=bool) for a in arrays.values()):
        raise ValueError('Episode arrays must be numeric [episode,time,feature] tensors')
    n,t,action_dim=arrays.actions.shape
    if n<1 or t<1 or action_dim<1:raise ValueError('Empty episode batch')
    for key in ('obs','ag'):
        if arrays[key].shape[:2]!=(n,t+1) or arrays[key].shape[2]<1:raise ValueError(f'Invalid {key} shape')
    if arrays.g.shape!=(n,t,arrays.ag.shape[2]) or arrays.dones.shape!=(n,t,1):
        raise ValueError('Goal/done dimensions do not match the episode')
    if not all(np.isfinite(a).all() for a in arrays.values()):raise ValueError('Nonfinite episode values')
    if not np.isin(arrays.dones,[0,1]).all():raise ValueError('Done flags must be binary')
    return arrays


def collect_episode(env,policy=None,*,seed=None,noise=False,on_frame=None):
    """Collect the complete source horizon, including steps after first success.

    Supports the legacy and Gymnasium goal-dictionary APIs. A policy is a source agent
    exposing get_action or a callable. None selects the task's oracle.
    """
    from . import environment_parameters
    horizon=environment_parameters(env)['max_timesteps'];cache=ReplayCache(horizon)
    reset=env.reset(seed=seed);obs=reset[0] if isinstance(reset,tuple) else reset
    if not isinstance(obs,dict):raise ValueError('Goal-dictionary environment required')
    cache.store_obs(obs);rewards=[];successes=[]
    if on_frame is not None:on_frame(0)
    for step in range(horizon):
        if policy is None:action=oracle_action(env,obs)
        elif hasattr(policy,'get_action'):action=policy.get_action(obs,noise=noise)
        else:action=policy(obs)
        action=np.asarray(action,float).copy()
        result=env.step(action)
        if len(result)==5:
            obs,reward,terminated,truncated,info=result;done=terminated or truncated
        else:obs,reward,done,info=result
        cache.store_transition(obs,action,done)
        if on_frame is not None:on_frame(step+1)
        rewards.append(float(reward));successes.append(bool(info.get('is_success',False)))
        if done and step+1<horizon:
            raise RuntimeError('Source fixed-horizon replay cannot silently pad an early-terminated episode')
    episode=validate_episodes(cache.pop())
    return episode,{'seed':seed,'steps':horizon,'success':successes[-1],
        'ever_success':any(successes),'first_success_step':next((i+1 for i,s in enumerate(successes) if s),None),
        'return':sum(rewards)}


def concatenate_episodes(batches):
    batches=[validate_episodes(batch) for batch in batches]
    if not batches:raise ValueError('No episodes supplied')
    return validate_episodes({key:np.concatenate([b[key] for b in batches]) for key in KEYS})


def save_episodes(path,batch,metadata=None):
    batch=validate_episodes(batch);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # File handles prevent NumPy from silently adding a suffix.
    with path.open('wb') as file:
        np.savez_compressed(file,**batch,metadata=json.dumps({'format':'surgical-sim-episodes-v1','metadata':metadata or {}}))


def load_episodes(path):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive['metadata']))
        if meta.get('format')!='surgical-sim-episodes-v1':raise ValueError('Unsupported episode format')
        batch=validate_episodes({key:archive[key].copy() for key in KEYS})
    return batch,meta['metadata']


def from_source_demonstrations(observations,actions):
    """Convert already-loaded upstream obs/acs arrays without opening pickle files."""
    actions=np.asarray(actions)
    if actions.ndim!=3:raise ValueError('Expected [episode,time,action]')
    n,t,_=actions.shape
    if len(observations)!=n:raise ValueError('Mismatched episode count')
    batches=[]
    for i in range(n):
        if len(observations[i])!=t+1:raise ValueError('Expected T+1 source observations')
        cache=ReplayCache(t);cache.store_obs(observations[i][0])
        for j in range(t):cache.store_transition(observations[i][j+1],actions[i,j],j==t-1)
        batches.append(cache.pop())
    return concatenate_episodes(batches)


def to_source_demonstrations(batch):
    """Return original in-memory obs/acs layout; canonical disk storage is numeric."""
    b=validate_episodes(batch);n,t,_=b.actions.shape;observations=[]
    for i in range(n):
        observations.append([{'observation':b.obs[i,j].copy(),'achieved_goal':b.ag[i,j].copy(),
            'desired_goal':b.g[i,max(0,j-1)].copy()} for j in range(t+1)])
    return {'obs':observations,'acs':b.actions.copy()}

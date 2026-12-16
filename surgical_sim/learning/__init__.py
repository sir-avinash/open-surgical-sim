"""Source-compatible state-based learning; backend imports remain lazy."""
from importlib import import_module
from pathlib import Path

AGENTS={'DDPG':'ddpg','DDPGBC':'ddpgbc','BC':'bc','DEX':'dex','SAC':'sac',
        'SQIL':'sqil','AWAC':'awac','AMP':'amp','CoL':'col','RLPD':'rlpd','RLIF':'rlif'}


def agent_config(name,device='cpu',**overrides):
    """Load the pinned Dev defaults; explicit overrides are retained in checkpoints."""
    if name not in AGENTS:raise ValueError(f'Unknown learning agent: {name}')
    import yaml
    from .utils import AttrDict
    cfg=yaml.safe_load((Path(__file__).parent/'configs'/f'{AGENTS[name]}.yaml').read_text())
    # Hydra/OmegaConf treats the source's bare 1e-3 rates as floats;
    # PyYAML's YAML-1.1 resolver otherwise leaves them as strings.
    for key in ('actor_lr','critic_lr','alpha_lr','disc_lr'):
        if key in cfg:cfg[key]=float(cfg[key])
    if name=='AWAC' and 'awac_log_prob_epsilon' in overrides:
        cfg['awac_log_prob_epsilon']=overrides['awac_log_prob_epsilon']
    unknown=set(overrides)-set(cfg)
    if unknown:raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
    cfg.update(overrides);cfg['device']=device
    cfg['sampler']=AttrDict(cfg['sampler'])
    return AttrDict(cfg)


def environment_parameters(env):
    from gymnasium import spaces
    if not isinstance(env.observation_space,spaces.Dict):
        raise ValueError('These source agents require a goal dictionary; ActiveTrack uses a different contract')
    s=env.observation_space
    if set(s.spaces)!={'observation','achieved_goal','desired_goal'}:
        raise ValueError('Expected the source goal observation dictionary')
    if any(len(v.shape)!=1 for v in s.spaces.values()) or len(env.action_space.shape)!=1:
        raise ValueError('Expected flat source state/action vectors')
    if s['achieved_goal'].shape!=s['desired_goal'].shape:
        raise ValueError('HER requires matching achieved and desired goal dimensions')
    legacy=getattr(getattr(env,'unwrapped',env),'legacy',env)
    return {'obs':s['observation'].shape[0],'achieved_goal':s['achieved_goal'].shape[0],
        'goal':s['desired_goal'].shape[0],'act':env.action_space.shape[0],
        'max_timesteps':legacy.max_episode_steps,'max_action':float(env.action_space.high[0]),
        'act_rand_sampler':env.action_space.sample}


def make_agent(name,env,device='cpu',**overrides):
    from .replay_buffer import HERSampler,HERSamplerSeq
    cfg=agent_config(name,device,**overrides);params=environment_parameters(env)
    sampler_class={'her':HERSampler,'her_seq':HERSamplerSeq}.get(cfg.sampler.type)
    if sampler_class is None:raise ValueError(f'Unsupported source sampler: {cfg.sampler.type}')
    reward=env.get_wrapper_attr('compute_reward') if hasattr(env,'get_wrapper_attr') else env.compute_reward
    sampler=sampler_class(cfg.sampler.strategy,cfg.sampler.k,reward)
    cls=getattr(import_module('.agents.'+AGENTS[name],__name__),name)
    if name=='AWAC' and 'awac_log_prob_epsilon' in cfg:
        from .awac_numerics import InteriorLikelihoodAWAC
        cls=InteriorLikelihoodAWAC
    agent=cls(params,sampler,cfg)
    agent.source_config=cfg
    agent.env_params={k:v for k,v in params.items() if k!='act_rand_sampler'}
    return agent


def make_replay(agent,capacity=100000,batch_size=256):
    from .replay_buffer import HerReplayBuffer
    if not isinstance(capacity,int) or capacity<agent.env_params['max_timesteps']:
        raise ValueError('Replay capacity must hold at least one full episode')
    if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Expected positive batch size')
    if type(agent).__name__=='DEX' and batch_size<agent.k:raise ValueError('DEX batch size must be at least k')
    return HerReplayBuffer(agent.env_params,capacity,batch_size,agent.sampler)

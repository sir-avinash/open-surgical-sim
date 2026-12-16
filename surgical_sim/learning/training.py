"""Single-process goal-task training with the pinned source update order."""
from pathlib import Path
import numpy as np
from . import make_replay,environment_parameters
from .episodes import collect_episode,validate_episodes,save_episodes,load_episodes,KEYS
from .checkpoint import save_checkpoint,load_checkpoint


class TrainingSession:
    """Episode-boundary checkpoints; environment physics is reset between episodes.

    Demonstrations populate both buffers, as in the source RLTrainer. BC uses
    policy collection without the random warmup. Other agents collect random
    actions before n_seed_steps, then use their published exploration policy.
    """
    def __init__(self,env,agent,demonstrations,*,seed=0,capacity=100000,batch_size=128,seed_steps=None,environment_identity=None):
        self.env,self.agent=env,agent;self.seed=int(seed)
        self.environment_identity=None if environment_identity is None else dict(environment_identity)
        self.horizon=environment_parameters(env)['max_timesteps']
        self.seed_steps=agent.source_config.n_seed_steps if seed_steps is None else int(seed_steps)
        if self.seed_steps<0:raise ValueError('Seed steps must be nonnegative')
        data=validate_episodes(demonstrations)
        if data.actions.shape[1]!=self.horizon:raise ValueError('Demonstrations must span the task horizon')
        expected={'obs':agent.dimo,'ag':agent.dimg,'g':agent.dimg,'actions':agent.dima,'dones':1}
        if any(data[key].shape[2]!=dim for key,dim in expected.items()):raise ValueError('Demonstration dimensions do not match the task')
        self.replay=make_replay(agent,capacity,batch_size);self.demos=make_replay(agent,capacity,batch_size)
        for i in range(data.actions.shape[0]):
            episode={key:value[i:i+1] for key,value in data.items()}
            self.replay.store_episode(type(data)(episode))
        for i in range(data.actions.shape[0]):
            episode=type(data)({key:value[i:i+1] for key,value in data.items()})
            self.demos.store_episode(episode);agent.update_normalizer(episode)
        self.steps=0;self.episodes=0

    def train_episode(self):
        is_bc=type(self.agent).__name__=='BC'
        warmup=not is_bc and self.steps<self.seed_steps
        episode_seed=self.seed+self.episodes
        self.env.action_space.seed(episode_seed)
        policy=(lambda obs:self.env.action_space.sample()) if warmup else self.agent
        episode,status=collect_episode(self.env,policy,seed=episode_seed,noise=True)
        self.replay.store_episode(episode);self.agent.update_normalizer(episode)
        metrics={} if warmup else self.agent.update(self.replay,self.demos)
        if not np.isfinite(list(metrics.values())).all():raise FloatingPointError(f'Nonfinite {type(self.agent).__name__} training metrics: {metrics}')
        self.steps+=self.horizon;self.episodes+=1
        return {'episode':self.episodes,'steps':self.steps,'warmup':warmup,'rollout':status,'metrics':dict(metrics)}

    def save(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        for name,buffer in [('replay',self.replay),('demos',self.demos)]:
            save_episodes(directory/f'{name}.npz',{key:value[:buffer.current_size] for key,value in buffer.buffers.items()},
                {'capacity_episodes':buffer.size,'batch_size':buffer.batch_size,'n_transitions_stored':buffer.n_transitions_stored})
        save_checkpoint(directory/'agent.pt',self.agent,step=self.steps,metadata={
            'episodes':self.episodes,'seed':self.seed,'seed_steps':self.seed_steps,'environment':self.environment_identity})

    def load(self,directory,*,validate_only=False):
        directory=Path(directory);loaded=[]
        for name,buffer in [('replay',self.replay),('demos',self.demos)]:
            batch,meta=load_episodes(directory/f'{name}.npz')
            if meta['capacity_episodes']!=buffer.size or meta['batch_size']!=buffer.batch_size:
                raise ValueError('Replay capacity/batch size differs from checkpoint')
            if any(batch[key].shape[1:]!=buffer.buffers[key].shape[1:] for key in KEYS):
                raise ValueError('Replay dimensions differ from checkpoint')
            if batch.actions.shape[0]>buffer.size:raise ValueError('Checkpoint exceeds replay capacity')
            loaded.append((buffer,batch,meta))
        state=load_checkpoint(directory/'agent.pt',self.agent,expected_environment=self.environment_identity,validate_only=validate_only)
        if validate_only:return state
        for buffer,batch,meta in loaded:
            for key,value in batch.items():buffer.buffers[key][:len(value)]=value
            buffer.current_size=batch.actions.shape[0];buffer.n_transitions_stored=meta['n_transitions_stored']
        self.steps=state['step'];self.episodes=state['metadata']['episodes']
        self.seed=state['metadata']['seed'];self.seed_steps=state['metadata']['seed_steps']
        return state

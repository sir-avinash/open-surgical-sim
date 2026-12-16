"""Experimental CPU/MPI loop adapted from pinned Dev trainer episode cores.

Sources: rl/trainers/{bc,rl}_trainer.py at cb797f3, MIT, Copyright 2021
Med-AIR@CUHK. Logging and original evaluation scheduling are not ported here.
Episode-boundary distributed checkpoints are a port extension. See LICENSE
and docs/learning.md for behavior and seed adaptations.
"""
import numpy as np
from .training import TrainingSession
from .episodes import collect_episode,validate_episodes
from .mpi import mpi_gather_experience_episode,mpi_sum


class DistributedTrainingSession(TrainingSession):
    """Gather full episodes on every rank; update only rank zero, then broadcast.

    Port seed scheduling uses base + rank + local collection round. Source
    BC counters are local; RL counters sum steps/episodes across workers.
    Normalizer accumulators and optimizer moments stay rank-local, as in source.
    Checkpoints retain separate state for every rank at an episode boundary.
    """
    def __init__(self,*args,**kwargs):
        from mpi4py import MPI
        self.comm=MPI.COMM_WORLD;self.rank=self.comm.Get_rank();self.workers=self.comm.Get_size()
        if self.workers<2:raise ValueError('Distributed training requires at least two workers')
        super().__init__(*args,**kwargs)
        self.rounds=0

    def train_episode(self):
        is_bc=type(self.agent).__name__=='BC'
        warmup=not is_bc and self.steps<self.seed_steps
        seed=self.seed+self.rank+self.rounds
        self.env.action_space.seed(seed)
        policy=(lambda obs:self.env.action_space.sample()) if warmup else self.agent
        # Source use_multiple_workers is bool; its `> 1` pre-collection guard
        # is never true. Preserve absence of that initial synchronization.
        episode,status=collect_episode(self.env,policy,seed=seed,noise=True)
        batch=validate_episodes(mpi_gather_experience_episode(episode))
        self.steps+=self.horizon if is_bc else int(mpi_sum(self.horizon))
        self.episodes+=1 if is_bc else int(mpi_sum(1))
        self.rounds+=1
        self.replay.store_episode(batch);self.agent.update_normalizer(batch)
        metrics={};error=None
        if not warmup:
            if self.rank==0:
                try:
                    metrics=self.agent.update(self.replay,self.demos)
                    if not np.isfinite(list(metrics.values())).all():
                        raise FloatingPointError(f'Nonfinite training metrics: {metrics}')
                except Exception as exception:
                    error=f'{type(exception).__name__}: {exception}'
            # Propagate root update failures before any worker enters broadcast.
            error=self.comm.bcast(error,root=0)
            if error is not None:raise RuntimeError('Rank-zero update failed: '+error)
            self.agent.sync_networks()
        return {'episode':self.episodes,'steps':self.steps,'round':self.rounds,
                'rank':self.rank,'warmup':warmup,'rollout':status,'metrics':dict(metrics)}

    def save(self,directory):
        from .distributed_checkpoint import save_distributed
        return save_distributed(self,directory)

    def load(self,directory):
        from .distributed_checkpoint import load_distributed
        return load_distributed(self,directory)

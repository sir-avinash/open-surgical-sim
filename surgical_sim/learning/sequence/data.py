"""Numeric episode adapter to pinned source sequence preprocessing.

Constructor removes directory/pickle I/O; preprocessing and inherited item
packing retain source behavior. MIT, Copyright 2021 Med-AIR@CUHK.
"""
import numpy as np
from ..episodes import validate_episodes,to_source_demonstrations
from .data_source import SurRoLDataset,SurRoLDataUtils,HindsightRelabeller,GOAL_DISTANCE,SCALE

class SequenceDataset(SurRoLDataset):

    def __init__(self, batch, seq_max_length, with_relabel=True):
        batch = validate_episodes(batch)
        if not isinstance(seq_max_length, int) or seq_max_length < batch.actions.shape[1]:
            raise ValueError('Sequence length must cover the complete episode')
        demo = to_source_demonstrations(batch)
        demo_obs, demo_acs = (demo['obs'], demo['acs'])
        self.T = seq_max_length
        self.returns_to_goal_scale = self.T
        self.times_to_goal_scale = self.T
        self.data = []
        observations = []
        goals = []
        for idx in range(len(demo_obs)):
            seq = {'observations': [], 'achieved_goals': [], 'goals': [], 'actions': [], 'rewards': [], 'returns_to_goal': [], 'times_to_goal': [], 'timesteps': [], 'success': False, 'success_t': -1}
            for t in range(len(demo_acs[idx])):
                seq['observations'].append(demo_obs[idx][t]['observation'])
                observations.append(demo_obs[idx][t]['observation'])
                seq['achieved_goals'].append(demo_obs[idx][t]['achieved_goal'])
                seq['goals'].append(demo_obs[idx][t]['desired_goal'])
                goals.append(demo_obs[idx][t]['desired_goal'])
                seq['actions'].append(demo_acs[idx][t])
                seq['rewards'].append(0.0 if np.linalg.norm(demo_obs[idx][t]['achieved_goal'] - demo_obs[idx][t]['desired_goal'], axis=-1) <= GOAL_DISTANCE * SCALE else -1.0)
                if seq['rewards'][-1] == 0.0:
                    seq['success'] = True
                    seq['success_t'] = t
                seq['timesteps'].append(t)
            seq['times_to_goal'] = SurRoLDataUtils.calculate_times_to_goal(seq, len(seq['observations']))
            seq['returns_to_goal'] = SurRoLDataUtils.calculate_returns_to_goal(seq, len(seq['observations']))
            seq['observations'] = np.array(seq['observations'])
            seq['achieved_goals'] = np.array(seq['achieved_goals'])
            seq['goals'] = np.array(seq['goals'])
            seq['actions'] = np.array(seq['actions'])
            seq['rewards'] = np.array(seq['rewards'])
            seq['returns_to_goal'] = np.array(seq['returns_to_goal'])
            seq['times_to_goal'] = np.array(seq['times_to_goal'])
            seq['timesteps'] = np.array(seq['timesteps'])
            self.data.append(seq)
        if with_relabel:
            relabeller = HindsightRelabeller(50)
            prop_data = relabeller.step_batch(self.data)
            print('[SurRoLDataset] original data sequence number: {}'.format(len(self.data)))
            print('[SurRoLDataset] propagated data sequence number: {}'.format(len(prop_data)))
            self.data += prop_data
        observations = np.array(observations)
        goals = np.array(goals)
        self.observations_mean = np.mean(observations, axis=0)
        self.observations_std = np.std(observations, axis=0) + 1e-06
        self.goals_mean = np.mean(goals, axis=0)
        self.goals_std = np.std(goals, axis=0) + 1e-06

"""Pinned Dev shared-backbone pretraining with injected numeric data and output paths.

MIT, Copyright 2021 Med-AIR@CUHK. The task subset, iteration budget and data
factory are caller supplied. Architecture, RNG order, per-task optimizer reset,
training equations and source checkpoint layout retain experiment_pretrain.
"""
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import transformers
from torch.utils.data import DataLoader
from .gpt2 import GPT2Model
from .goal_conditioned import GoalConditionedDecisionTransformer
from .seq_trainer import SequenceTrainer, MultiObjectiveSequenceTrainer


def pretrain(variant, task_information, dataset_factory, output, *, iterations=10):
    if iterations < 1 or not task_information:
        raise ValueError('Expected positive iterations and at least one task')
    if variant['hidden_size'] != 128:
        raise ValueError('The source shared backbone requires hidden_size=128')
    for task, dimensions in task_information.items():
        if not isinstance(task, str) or not task or Path(task).name != task or task in ('.', '..'):
            raise ValueError('Task names must be single directory names')
        if any(dimensions[key] < 1 for key in ('observation_dim', 'goal_dim', 'action_dim')):
            raise ValueError('Task dimensions must be positive')
    output = Path(output)
    device = torch.device(variant['device'])
    hidden_size = variant['hidden_size']
    max_ep_len = variant['max_ep_len']
    action_tanh = variant['action_tanh']
    tasks_sequence = list(task_information)
    tasks_modules = {}
    for task in tasks_sequence:
        observation_dim = task_information[task]['observation_dim']
        goal_dim = task_information[task]['goal_dim']
        action_dim = task_information[task]['action_dim']
        tasks_modules[task] = {'embed_timestep': nn.Embedding(max_ep_len, hidden_size), 'embed_return': torch.nn.Linear(1, hidden_size), 'embed_time_to_goal': torch.nn.Linear(1, hidden_size), 'embed_state': torch.nn.Linear(observation_dim, hidden_size), 'embed_goal': torch.nn.Linear(goal_dim, hidden_size), 'embed_action': torch.nn.Linear(action_dim, hidden_size), 'embed_ln': nn.LayerNorm(hidden_size), 'predict_state': torch.nn.Linear(hidden_size, observation_dim), 'predict_goal': torch.nn.Linear(hidden_size, goal_dim), 'predict_action': nn.Sequential(*[nn.Linear(hidden_size, action_dim)] + ([nn.Tanh()] if action_tanh else [])), 'predict_return': torch.nn.Linear(hidden_size, 1), 'predict_time_to_goal': torch.nn.Linear(hidden_size, 1)}
    config = transformers.GPT2Config(vocab_size=1, n_embd=128, n_layer=8, n_head=4, n_inner=512, activation_function='relu', n_positions=1024, resid_pdrop=0.1, attn_pdrop=0.1)
    GPT_backbone = GPT2Model(config)
    history = []
    for iter in range(iterations):
        print('*' * 50)
        print('Start training iter: {}'.format(iter + 1))
        loss_mean = {}
        loss_std = {}
        np.random.shuffle(tasks_sequence)
        for task in tasks_sequence:
            print('Training iter: {}, task: {}'.format(iter + 1, task))
            model = GoalConditionedDecisionTransformer(state_dim=None, goal_dim=None, act_dim=None, max_length=100, max_ep_len=None, hidden_size=hidden_size, n_layer=None, n_head=None, n_inner=None, activation_function=None, n_positions=None, resid_pdrop=None, attn_pdrop=None, GPT_backbone=GPT_backbone, embed_timestep=tasks_modules[task]['embed_timestep'], embed_return=tasks_modules[task]['embed_return'], embed_time_to_goal=tasks_modules[task]['embed_time_to_goal'], embed_state=tasks_modules[task]['embed_state'], embed_goal=tasks_modules[task]['embed_goal'], embed_action=tasks_modules[task]['embed_action'], embed_ln=tasks_modules[task]['embed_ln'], predict_state=tasks_modules[task]['predict_state'], predict_goal=tasks_modules[task]['predict_goal'], predict_action=tasks_modules[task]['predict_action'], predict_return=tasks_modules[task]['predict_return'], predict_time_to_goal=tasks_modules[task]['predict_time_to_goal'])
            model.to(device=device)
            if variant['multi_gpu']:
                model = nn.DataParallel(model)
            surrol_dataset = dataset_factory(task)
            surrol_dataloader = DataLoader(dataset=surrol_dataset, batch_size=variant['batch_size'], shuffle=True)
            offline_data_obs_mean, offline_data_obs_std, offline_data_goal_mean, offline_data_goal_std = surrol_dataset.pop_normalization_parameters()
            warmup_steps = 10000
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda steps: min((steps + 1) / warmup_steps, 1))
            loss_function = lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a) ** 2)
            if variant['multi_objective']:
                trainer = MultiObjectiveSequenceTrainer(model=model, optimizer=optimizer, data_loader=surrol_dataloader, loss_fn=loss_function, device=device, scheduler=scheduler, multi_gpu=variant['multi_gpu'], random_mask_reconstruction=variant['random_reconstruction'])
            else:
                trainer = SequenceTrainer(model=model, optimizer=optimizer, data_loader=surrol_dataloader, loss_fn=loss_function, device=device, scheduler=scheduler)
            training_outputs = trainer.train_iteration(dataset_repeat_per_iter=1, iter_num=iter + 1, print_logs=False)
            loss_mean[task] = training_outputs['training/train_loss_mean']
            loss_std[task] = training_outputs['training/train_loss_std']
            for module_name, module in tasks_modules[task].items():
                if not os.path.exists(str(output / task / module_name)):
                    os.makedirs(str(output / task / module_name))
                torch.save(module.state_dict(), output / task / module_name / f'{iter + 1}.pth')
        if not os.path.exists(str(output / 'gpt_backbone')):
            os.makedirs(str(output / 'gpt_backbone'))
        torch.save(GPT_backbone.state_dict(), output / 'gpt_backbone' / f'gpt_{iter + 1}.pth')
        for task in tasks_sequence:
            print('iter: {}, task: {}, loss mean: {}, loss std: {}'.format(iter + 1, task, loss_mean[task], loss_std[task]))
        history.append({'task_order': tasks_sequence.copy(), 'loss_mean': loss_mean, 'loss_std': loss_std})
    return history

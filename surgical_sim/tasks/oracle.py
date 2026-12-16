"""Adapt source oracle results for shared rollout and replay consumers."""
import numpy as np


def oracle_action(env, observation):
    """Return an owned action vector while retaining original task oracle APIs.

    Dev Peg Board and Panel return (action, waypoint_index). Plain numeric
    tuples remain valid action vectors, including two-dimensional actions.
    """
    unwrapped = getattr(env, 'unwrapped', env)
    task = getattr(unwrapped, 'legacy', unwrapped)
    result = task.get_oracle_action(observation)
    shape = env.action_space.shape
    if isinstance(result, tuple) and len(result) == 2 and np.shape(result[0]) == shape:
        result = result[0]
    action = np.asarray(result, dtype=float)
    if action.shape != shape or not np.isfinite(action).all():
        raise ValueError(f'Oracle must return a finite action vector of shape {shape}')
    return action.copy()

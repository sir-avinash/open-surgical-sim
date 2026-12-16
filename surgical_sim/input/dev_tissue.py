"""Supported controls from Dev needle_pick_soft.keyboard_control (MIT, Med-AIR).

Window/event ownership belongs to the caller. The pinned n/m/p/o branches refer
to unbound function-local variables and crash; they are explicitly unsupported.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TissueInput:
    action: np.ndarray
    threshold: float
    reset_needle: bool
    reset_tissue: bool


def tissue_input(*, down=(), triggered=(), released=(), step_size=.1):
    """Translate one input frame; keys are lowercase strings.

    c-down overrides c-release, translation keys sum, and threshold returns to
    .01 every frame except while c is down (.03). No yaw key exists upstream.
    Resets respond to triggers rather than held keys. Unknown keys are ignored.
    """
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError('Expected a positive finite step size')
    down, triggered, released = set(down), set(triggered), set(released)
    unsupported = down & {'n','m','p','o'}
    if unsupported:
        raise NotImplementedError('Pinned source controls have unbound local variables: '+', '.join(sorted(unsupported)))
    action = np.zeros(5, dtype=np.float64)
    for key, axis, sign in (('q',0,1),('e',0,-1),('a',1,-1),('d',1,1),('z',2,1),('x',2,-1)):
        if key in down:
            action[axis] += sign*step_size
    threshold = .01
    if 'c' in down:
        action[4] = -.5
        threshold = .03
    elif 'c' in released:
        action[4] = 1.
    return TissueInput(action, threshold, 'r' in triggered, 't' in triggered)


def apply_tissue_input(command, env, *, reset_needle, reset_tissue):
    """Apply source reset/action order to explicit backend callbacks.

    reset_needle must restore the saved needle COM position with identity
    rotation, as upstream. reset_tissue resets particles independently of the
    needle. This does not advance either simulator or read operating-system keys.
    """
    if command.reset_needle:
        reset_needle()
    if command.reset_tissue:
        reset_tissue()
    env.threshold = command.threshold
    # Upstream clears its scratch action immediately after dispatch. Keep the
    # recorded command's array intact by passing an independent scratch copy.
    action = command.action.copy()
    env._set_action(action)
    action.fill(0)

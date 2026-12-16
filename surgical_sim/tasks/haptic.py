"""Pinned Dev NeedleRingsHaptic input mapping; no device or force-feedback I/O.

Adapted from the MIT-licensed SurRoL get_oracle_action implementation.
"""
import math
import numpy as np


def needle_rings_haptic_action(right, left):
    """Map device samples (x, y, z, angle radians, button) to two PSM actions.

    The source samples into float32 buffers. Button 2 zeroes all five action
    coordinates, including the jaw; it does not preserve the prior jaw command.
    This function preserves raw source gains; the environment clips on step.
    """
    action = np.zeros(10)
    for offset, sample in ((0, right), (5, left)):
        sample = np.asarray(sample, dtype=np.float32)
        if sample.shape != (5,) or not np.isfinite(sample).all():
            raise ValueError('Expected finite device sample (5,)')
        if sample[4] != 2:
            action[offset] = sample[2] * .15
            action[offset + 1] = sample[0] * .15
            action[offset + 2] = sample[1] * .15
            action[offset + 3] = -sample[3] / math.pi * 180 * .08
        if sample[4] == 0:
            action[offset + 4] = 1
        elif sample[4] == 1:
            action[offset + 4] = -.5
    return action

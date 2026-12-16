"""Unregistered Dev haptic task with injected sample readers, without device I/O."""
import numpy as np
from .needle_rings import NeedleRings
from surgical_sim.tasks.haptic import needle_rings_haptic_action


class NeedleRingsHaptic(NeedleRings):
    RING_CENTERS=((2.7,-.15),(2.7,0),(2.7,.15),(2.9,-.15),(2.9,0),(2.9,.15))
    NEEDLE_SCALE=2.25

    def __init__(self, right_reader, left_reader, seed=None, *, max_episode_steps=100):
        """Readers fill a provided float32 five-element buffer, as in source.

        Readers are called left then right. They may replay recorded samples;
        this class does not initialize devices, schedulers or force feedback.
        """
        if not callable(right_reader) or not callable(left_reader):
            raise TypeError('Provide callable right and left device sample readers')
        self.right_reader=right_reader;self.left_reader=left_reader
        super().__init__(seed=seed,max_episode_steps=max_episode_steps)

    def get_oracle_action(self,obs):
        left=np.zeros(5,dtype=np.float32);self.left_reader(left)
        right=np.zeros(5,dtype=np.float32);self.right_reader(right)
        return needle_rings_haptic_action(right,left)

"""Execute pinned source methods with controlled scene inputs, without hardware."""
import ast
import hashlib
import json
import contextlib
import io
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.tasks import match_board_interactive as port

CASES=(('original','match_board_org.py','MatchBoard','psm_env_pegboard.py'),
       ('haptic','match_board_org.py','MatchBoardHaptic','psm_env_pegboard.py'),
       ('full-dof','match_board.py','MatchBoardFullDof','psm_env_full.py'),
       ('full-haptic','match_board.py','MatchBoardHaptic','psm_env_full.py'))




class MatchBoardInteractiveContracts(unittest.TestCase):


    def test_invalid_variant_is_rejected(self):
        for function in (port.workspace,port.layout):
            with self.assertRaises(ValueError):function(variant='rl')


if __name__=='__main__':unittest.main()

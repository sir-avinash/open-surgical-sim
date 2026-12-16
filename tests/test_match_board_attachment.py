import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from surgical_sim.tasks.match_board_attachment import MatchBoardAttachment


class MatchBoardAttachmentTests(unittest.TestCase):

    def test_unactivated_open_does_not_remove_height_attachment(self):
        released=[]
        port=MatchBoardAttachment(lambda:SimpleNamespace(release=lambda:released.append(True)),lambda enabled:None,3.)
        port.update(3.05,[False,False])
        self.assertIsNotNone(port.attachment)
        port.command(.5,[False,False])
        self.assertIsNotNone(port.attachment)
        port.update(3.05,[False,False])
        self.assertIsNone(port.attachment)
        self.assertEqual(released,[True])


if __name__=='__main__':unittest.main()

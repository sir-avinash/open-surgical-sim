import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from surgical_sim.tasks.pick_place_full_attachment import PickPlaceFullAttachment


class FullAttachmentTests(unittest.TestCase):

    def test_selected_frame_contacted_child_and_release(self):
        calls=[]
        item=PickPlaceFullAttachment(lambda *args:calls.append(args) or SimpleNamespace(release=lambda:calls.append('release')),
            lambda *args:None,[8,9,10],8)
        item.command(0,-1,[[9],[10]]);self.assertEqual(item.activated,0)
        item.update(0,0,[[9],[10]]);self.assertIsNone(item.constraint_id)
        item.update(0,0,[[10],[10]]);self.assertEqual(calls,[(0,8,10,20.)])
        item.update(0,0,[[],[]]);self.assertEqual(calls[-1],'release');self.assertEqual(item.activated,-1)


if __name__=='__main__':unittest.main()

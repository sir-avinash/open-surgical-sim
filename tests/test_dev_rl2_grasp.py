"""Execute original RL_2 callbacks to validate the port's decision boundary."""
import ast
import contextlib
import io
import itertools
from pathlib import Path
from types import SimpleNamespace
import unittest
from surgical_sim.tasks.dev_rl2_grasp import attachment_decision


class DevRL2GraspTests(unittest.TestCase):

    def test_other_contact_frame_does_not_silently_change_selected_child(self):
        kwargs=dict(selected_object=9,activated=0,has_constraint=False,requirement_met=True)
        result=attachment_decision([10],[10],[9,10],**kwargs)
        self.assertEqual((result.frame_body,result.child_body,result.max_force),(10,9,30.))
        for override in ({'activated':-1},{'block_gripper':True},{'has_object':False}):
            self.assertEqual(attachment_decision([9],[9],[9,10],**(kwargs|override)).operation,'skip')


if __name__=='__main__':unittest.main()

import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from surgical_sim.backends.contact_manifold import ContactManifold


class ContactManifoldTests(unittest.TestCase):

    def test_reject_invalid_inputs_without_changing_cache(self):
        for threshold in (0,-1,float('nan')):
            with self.assertRaises(ValueError):ContactManifold(threshold)
        manifold=ContactManifold(.01)
        with self.assertRaises(ValueError):manifold.add([0,0,0],[0,0,0],[0,0,0],0)
        self.assertEqual(manifold.points,[])
        with self.assertRaises(ValueError):manifold.refresh([0]*7,[0]*7)


if __name__=='__main__':unittest.main()

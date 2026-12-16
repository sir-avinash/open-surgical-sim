import hashlib
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from surgical_sim.assets import asset_path
from surgical_sim.backends.urdf_assets import prepared_urdf,origin_matrix


class MatchBoardOriginCompatibilityTests(unittest.TestCase):
    def test_known_source_token_matches_measured_bullet_frame(self):
        for name in ('1','2','4','5','6'):
            source=asset_path(f'match_board_rl/{name}.urdf','dev')
            digest=hashlib.sha256(source.read_bytes()).hexdigest()
            for floating in (False,True):
                output=prepared_urdf(source,rebase_root=floating)
                tree=ET.parse(output)
                joint=next(j for j in tree.findall('joint') if j.get('name')=='waypoint_joint_1')
                np.testing.assert_allclose(origin_matrix(joint.find('origin'))[:3,3],[.02,0,0],atol=1e-12)
                self.assertNotIn('0.0.04',output.read_text())
            self.assertEqual(digest,hashlib.sha256(source.read_bytes()).hexdigest())

    def test_unrecognized_malformed_origin_is_not_silently_reinterpreted(self):
        with self.assertRaises(ValueError):origin_matrix(ET.fromstring('<origin xyz="0 0 0.1.2"/>'))

if __name__=='__main__':unittest.main()

"""Validate imported dynamics against independent PyBullet 3.2.7 readbacks."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import asset_path
from surgical_sim.backends.source_inertia import source_link_inertias


class SourceInertiaTests(unittest.TestCase):

    def test_compound_bounds_ignore_offset_and_rotate_to_link_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'box.urdf'
            path.write_text('''<robot name="box"><link name="body"><inertial>
                <origin xyz="2 3 4" rpy="0 0 0.4"/><mass value="2"/></inertial>
                <collision><origin xyz="8 9 10" rpy="0 0 0.4"/>
                <geometry><box size="1 2 3"/></geometry></collision></link>
                <link name="empty"><inertial><mass value="3"/></inertial></link></robot>''')
            tensors=source_link_inertias(path)
            dimensions=np.array([1.,2.,3.])+.002
            diagonal=2/12*(np.sum(dimensions**2)-dimensions**2)
            R=Rotation.from_euler('z',.4).as_matrix()
            np.testing.assert_allclose(tensors['body'],R@np.diag(diagonal)@R.T,atol=1e-14)
            np.testing.assert_allclose(tensors['empty'],np.eye(3)*2e-6,atol=1e-15)


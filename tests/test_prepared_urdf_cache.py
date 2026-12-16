"""Expanded collision meshes remain valid after a cache/check-out move."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from surgical_sim.backends.urdf_assets import prepared_urdf


class PreparedCacheTests(unittest.TestCase):
    def test_cached_expanded_meshes_survive_relocation(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            source=base/'source';source.mkdir()
            (source/'parts.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\no first\nf 1 2 3\no second\nf 1 3 4\n')
            urdf=source/'fixture.urdf'
            urdf.write_text('<robot name="fixture"><link name="root"><collision><geometry><mesh filename="parts.obj"/></geometry></collision></link></robot>')
            before=base/'before';after=base/'after'
            with patch('surgical_sim.backends.urdf_assets.ROOT',before):
                original=prepared_urdf(urdf)
                content=original.read_bytes()
            shutil.move(str(before),str(after))
            with patch('surgical_sim.backends.urdf_assets.ROOT',after):
                relocated=prepared_urdf(urdf)
            self.assertEqual(relocated.read_bytes(),content)
            meshes=ET.parse(relocated).findall('.//collision/geometry/mesh')
            self.assertEqual(len(meshes),2)
            for mesh in meshes:
                name=Path(mesh.get('filename'))
                self.assertFalse(name.is_absolute())
                self.assertTrue((relocated.parent/name).is_file())
            self.assertFalse(before.exists())


if __name__=='__main__':unittest.main()

import json
import struct
import time
import unittest
import numpy as np
import warp as wp
from fastapi.testclient import TestClient
from surgical_sim.studio.rig import PlacedAsset, SceneSpec
from surgical_sim.studio.server import build_ui, create_app, material_dropdown_choices, preset_slots, default_spec
from surgical_sim.studio.session import StudioSession
from surgical_sim.studio.catalog import SCENES, SLOTS


def decode(blob):
    n = struct.unpack('<I', blob[4:8])[0]
    header = json.loads(blob[8:8 + n])
    arrays = [np.frombuffer(blob, dtype=a['dtype'], count=int(np.prod(a['shape'])), offset=8 + n + a['offset']).reshape(a['shape'])
              for a in header['arrays']]
    return header, arrays


class RoutesBeforeBuildTests(unittest.TestCase):
    def test_idle_server_serves_the_viewer_and_reports_no_scene(self):
        client = TestClient(create_app(StudioSession()))
        self.assertEqual(client.get('/studio/status').json()['status'], 'idle')
        self.assertEqual(client.get('/studio/scene').status_code, 404)
        self.assertEqual(client.get('/studio/frame?since=0').status_code, 204)
        page = client.get('/studio/viewer')
        self.assertEqual(page.status_code, 200)
        self.assertIn('viewer.js', page.text)
        self.assertIn('importmap', page.text)
        js = client.get('/studio/static/viewer.js')
        self.assertEqual(js.status_code, 200)
        self.assertIn('javascript', js.headers['content-type'])
        self.assertGreater(len(client.get('/studio/static/vendor/three.module.min.js').content), 400000)
        self.assertEqual(client.get('/studio/static/vendor/nothing.js').status_code, 404)

    def test_malformed_input_is_rejected_without_error(self):
        client = TestClient(create_app(StudioSession()))
        self.assertEqual(client.post('/studio/input', content=b'not json').status_code, 400)
        self.assertEqual(client.post('/studio/input', json=[1, 2]).status_code, 400)
        self.assertEqual(client.post('/studio/input', json={'arms': []}).status_code, 200)   # no scene yet: ignored


@unittest.skipUnless(wp.is_cuda_available(), 'the deformable solver needs a CUDA device')
class LiveSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = StudioSession()
        cls.session.build(SceneSpec(arms=2, assets=[PlacedAsset('tear_strip', 'membrane', 0, 0, pin='left'),
                                                    PlacedAsset('needle', 'rigid', .1, .1)]))
        cls.client = TestClient(create_app(cls.session))
        time.sleep(1.0)

    @classmethod
    def tearDownClass(cls):
        cls.session.shutdown()

    def frame(self):
        r = self.client.get('/studio/frame?since=0')
        self.assertEqual(r.status_code, 200)
        return decode(r.content)

    def test_scene_and_frame_packets_decode_and_agree(self):
        scene, parts = decode(self.client.get('/studio/scene').content)
        header, arrays = self.frame()
        self.assertEqual(scene['generation'], header['generation'])
        self.assertEqual(arrays[0].shape, (len(scene['bodies']), 7))
        self.assertEqual(len(parts), 2 * scene['meshes'])
        self.assertEqual(scene['deformable_info'], [{'name': 'asset0_tear_strip', 'material': 'membrane'}])
        self.assertEqual(len(header['tools']), 2)
        self.assertEqual(self.session.status_dict()['status'], 'running')
        self.assertGreater(header['timing']['rt'], 0.3)
        for t in header['tools']:
            for key in ('tip', 'target', 'lag', 'rigid_force', 'tissue_force', 'pinch', 'jaw_torque', 'reachable'):
                self.assertIn(key, t)

    def test_deformable_surface_arrives_with_every_channel(self):
        for _ in range(6):
            header, arrays = self.frame()
            if header['meshes']:
                break
            time.sleep(.1)
        self.assertEqual(len(header['meshes']), 1)
        mesh = header['meshes'][0]
        verts, faces, normals, strain, torn, fixed = arrays[1:7]
        self.assertEqual(verts.shape, (mesh['vertices'], 3))
        self.assertEqual(faces.size, 3 * mesh['faces'])
        self.assertEqual(normals.shape, verts.shape)
        self.assertTrue(strain.shape == torn.shape == fixed.shape == (mesh['vertices'],))
        self.assertLess(faces.max(), mesh['vertices'])
        self.assertGreater(fixed.max(), .3)                                          # the pinned end is marked

    def test_teleop_input_moves_the_instrument_and_pause_freezes_time(self):
        before = self.frame()[0]['tools'][0]['tip']
        self.assertEqual(self.client.post('/studio/input', json={'arms': [{'set': [2.9, .25, 3.7]}]}).status_code, 200)
        time.sleep(3.0)
        after = self.frame()[0]['tools'][0]
        self.assertGreater(np.linalg.norm(np.array(after['tip']) - np.array(before)), .05)
        np.testing.assert_allclose(after['tip'], [2.9, .25, 3.7], atol=.02)
        self.client.post('/studio/input', json={'actions': ['pause']})
        time.sleep(.5)
        t0 = self.frame()[0]
        time.sleep(.6)
        self.assertEqual(self.frame()[0]['time'], t0['time'])
        self.assertTrue(t0['paused'])
        self.client.post('/studio/input', json={'actions': ['resume']})
        time.sleep(.5)
        self.assertGreater(self.frame()[0]['time'], t0['time'])

    def test_instrument_yields_to_tissue_in_proportion_to_the_compliance_setting(self):
        self.session.submit({'arms': [{'set': [2.75, 0.0, 3.7], 'open': 0., 'yaw': 1.5707}]})
        time.sleep(2.5)
        yields = {}
        for compliance in (0., .004):
            self.session.set_option(compliance=compliance)
            self.session.submit({'arms': [{'set': [2.75, 0.0, 3.386]}]})
            time.sleep(2.5)
            tool = self.frame()[0]['tools'][0]
            yields[compliance] = (tool['lag'], tool['tissue_force'])
            self.session.submit({'arms': [{'set': [2.75, 0.0, 3.7]}]})
            time.sleep(1.5)
        self.session.set_option(compliance=.002)
        self.assertLess(yields[0.][0], .005)                                      # rigid: reaches its target
        self.assertGreater(yields[.004][0], .01)                                  # compliant: stops short of it
        self.assertLess(yields[.004][1], yields[0.][1])                           # and so pushes with less force

    def test_invalid_commands_are_ignored_or_rejected(self):
        for body in ('{"arms": [{"vel": [1, 2]}]}', '{"arms": [{"set": [NaN, 0, 0]}]}', '{"scope": [1, 1]}'):
            r = self.client.post('/studio/input', content=body, headers={'Content-Type': 'application/json'})
            self.assertEqual(r.status_code, 400, body)
        self.client.post('/studio/input', json={'actions': ['launch_missiles']})
        self.session.set_option(speed=1.5)
        with self.assertRaises(KeyError):
            self.session.set_option(nonsense=1)
        self.session.set_option(speed=1.)


@unittest.skipUnless(wp.is_cuda_available(), 'the deformable solver needs a CUDA device')
class RebuildTests(unittest.TestCase):
    def setUp(self):
        self.session = StudioSession()
        self.session.build(SceneSpec(arms=2, assets=[PlacedAsset('tear_strip', 'membrane', 0, 0)]))
        self.client = TestClient(create_app(self.session))

    def tearDown(self):
        self.session.shutdown()

    def test_rebuilding_bumps_the_generation_and_replaces_the_scene(self):
        generation = self.session.generation
        self.session.build(SceneSpec(arms=1, assets=[]))
        time.sleep(.8)
        scene, _ = decode(self.client.get('/studio/scene').content)
        self.assertEqual(scene['generation'], generation + 1)
        self.assertEqual(scene['arms'], 1)
        self.assertEqual(scene['deformable_info'], [])
        header, arrays = decode(self.client.get('/studio/frame?since=0').content)
        self.assertEqual(header['generation'], generation + 1)
        self.assertEqual(len(header['tools']), 1)

    def test_invalid_scene_reports_an_error_and_keeps_serving(self):
        with self.assertRaises(ValueError):
            self.session.build(SceneSpec(arms=3))
        self.assertEqual(self.client.get('/studio/status').json()['status'], 'error')
        self.assertEqual(self.client.get('/studio/viewer').status_code, 200)
        self.session.build(SceneSpec(arms=1, assets=[]))                              # recovers




class UiTests(unittest.TestCase):
    def test_ui_builds_and_presets_fill_every_slot(self):
        demo = build_ui(StudioSession())
        self.assertGreater(len(demo.blocks), 40)
        for name in SCENES:
            values = preset_slots(name)
            self.assertEqual(len(values), 5 * SLOTS)
        self.assertEqual(default_spec().assets[0].key, SCENES['Tissue palpation and tearing'][0][0])
        self.assertEqual([v for _, v in material_dropdown_choices('needle')], ['rigid'])
        self.assertIn('membrane', [v for _, v in material_dropdown_choices('tear_strip')])


if __name__ == '__main__':
    unittest.main()

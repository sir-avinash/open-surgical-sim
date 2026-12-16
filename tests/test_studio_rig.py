import json
import struct
import unittest
import numpy as np
from surgical_sim.studio.catalog import TABLE_TOP
from surgical_sim.studio.colliders import ColliderBank
from surgical_sim.studio.export import pack, scene_geometry
from surgical_sim.studio.rig import PlacedAsset, Rig, SceneSpec


def unpack(blob):
    n = struct.unpack('<I', blob[4:8])[0]
    header = json.loads(blob[8:8 + n])
    arrays = [np.frombuffer(blob, dtype=a['dtype'], count=int(np.prod(a['shape'])), offset=8 + n + a['offset']).reshape(a['shape'])
              for a in header['arrays']]
    return header, arrays


class RigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Rig(SceneSpec(arms=2, assets=[PlacedAsset('block_mesh', 'rigid', .1, -.1), PlacedAsset('soft_block', 'rigid', -.1, .1)]))
        cls.rig.step(240)

    def test_resting_contacts_report_the_weight_of_each_asset(self):
        by_asset = {}
        for c in self.rig.contacts():
            if c['b'] == 'world' or 'table' in c['a'] + c['b']:
                name = c['a'] if 'asset' in c['a'] else c['b']
                by_asset[name.split('/')[0]] = by_asset.get(name.split('/')[0], 0.) + c['normal']
        # Wooden block 0.5 kg and the rigid 14 x 14 x 4.5 cm block (density 1000 -> 0.882 kg) at g = 9.81.
        self.assertAlmostEqual(by_asset['asset0_block_mesh'], .5 * 9.81, delta=.15)
        self.assertAlmostEqual(by_asset['asset1_soft_block'], .14 * .14 * .045 * 1000 * 9.81, delta=.2)

    def test_arm_follows_tip_target_and_refuses_unreachable_ones(self):
        rig = self.rig
        self.assertTrue(rig.move_arm(0, tip=[2.8, .1, TABLE_TOP + .2]))
        rig.step(200)
        np.testing.assert_allclose(rig.tip_pose(0)[0], [2.8, .1, TABLE_TOP + .2], atol=.01)
        before = rig.arms[0].tip.copy()
        far = rig.move_arm(0, tip=[2.8, .1, TABLE_TOP + .2], yaw=1.19)      # yaw beyond what the wrist can realise at this pose
        self.assertEqual(far, rig.arms[0].reachable)
        np.testing.assert_allclose(rig.arms[0].tip, before)
        low = rig.move_arm(0, tip=[2.8, .1, 0.])                              # clamped to the workspace box
        self.assertGreaterEqual(rig.arms[0].tip[2], TABLE_TOP)

    def test_compliance_offset_displaces_the_tip_but_not_the_operator_target(self):
        rig = self.rig
        target = [2.8, -.1, TABLE_TOP + .25]
        rig.move_arm(1, tip=target)
        rig.step(200)
        flat = rig.tip_pose(1)[0].copy()
        rig.move_arm(1, tip=target, offset=[0., 0., .03])
        rig.step(200)
        np.testing.assert_allclose(rig.arms[1].tip, target)                       # the target is untouched
        self.assertAlmostEqual(rig.tip_pose(1)[0][2] - flat[2], .03, delta=.004)
        rig.move_arm(1, tip=target)
        self.assertEqual(float(np.linalg.norm(rig.arms[1].offset)), 0.)

    def test_jaw_opening_command_is_clamped_and_locked_for_probe(self):
        rig = self.rig
        rig.move_arm(1, open_fraction=5.)
        self.assertEqual(rig.arms[1].open, 1.)
        rig.move_arm(1, open_fraction=-1.)
        self.assertEqual(rig.arms[1].open, 0.)

    def test_scope_joints_are_clamped_and_camera_is_finite(self):
        rig = self.rig
        rig.set_scope({'pitch_end': 9., 'yaw': -9.})
        self.assertLessEqual(rig.scope_q['pitch_end'], 1.16)
        self.assertGreaterEqual(rig.scope_q['yaw'], -1.58)
        eye, target, up, fov = rig.scope_camera()
        self.assertTrue(np.isfinite([*eye, *target, *up]).all())
        self.assertAlmostEqual(fov, 60.)
        rig.set_scope({'pitch_end': .6, 'yaw': 0.})

    def test_colliders_cover_jaws_and_one_grip_pad_per_arm(self):
        bank = ColliderBank(self.rig)
        labels = bank.labels()
        self.assertEqual(sum('grip_pad' in l for l in labels), 2)
        self.assertEqual(sum('gripper' in l for l in labels), 4)
        snap = bank.snapshot()
        self.assertEqual(snap.count, len(labels))
        self.assertTrue(np.isfinite(snap.centers).all() and np.isfinite(snap.linear).all())
        pad = [n for n, l in enumerate(labels) if 'grip_pad' in l][0]
        jaw = [n for n, l in enumerate(labels) if 'gripper' in l][0]
        self.assertGreater(snap.halves[pad][0], snap.halves[jaw][0])      # the pad encloses both blades

    def test_pack_round_trip_and_scene_geometry(self):
        header, arrays = scene_geometry(self.rig.robot.model, self.rig.robot.builder)
        blob = pack(header, arrays)
        self.assertEqual(blob[:4], b'SFR1')
        decoded, parts = unpack(blob)
        self.assertEqual(len(parts), 2 * header['meshes'])
        self.assertEqual(len(decoded['bodies']), self.rig.robot.model.body_count)
        a = np.arange(7, dtype=np.float32)
        _, (b,) = unpack(pack({'x': 1}, [a]))
        np.testing.assert_array_equal(a, b)


class ScopeViewTests(unittest.TestCase):
    @staticmethod
    def table_hit(scope):
        rig = Rig(SceneSpec(scope=scope, arms=1))
        rig.step(240)
        eye, target, up, fov = rig.scope_camera()
        d = (target - eye) / np.linalg.norm(target - eye)
        return eye + (TABLE_TOP - eye[2]) / d[2] * d, fov

    def test_every_ecm_scope_looks_at_the_work_area_and_angled_scope_is_offset_by_its_tilt(self):
        straight, fov0 = self.table_hit('ecm_0')
        angled, fov30 = self.table_hit('ecm_30')
        wide, fov90 = self.table_hit('ecm_wide')
        for point in (straight, angled, wide):
            self.assertTrue(2.3 < point[0] < 3.2 and abs(point[1]) < .15, point)
        np.testing.assert_allclose(straight, wide, atol=.01)
        self.assertGreater(np.linalg.norm(straight - angled), .05)       # a different view axis, not a copy of the 0 degree scope
        self.assertEqual((fov0, fov30, fov90), (60., 60., 90.))


class ProbeRigTests(unittest.TestCase):

    def test_invalid_specs_are_rejected(self):
        for kwargs in ({'instrument': 'nope'}, {'arms': 3}, {'scope': 'nope'},
                       {'assets': [PlacedAsset('needle', 'tissue')]}, {'assets': [PlacedAsset('soft_block', 'tissue', pin='middle')]}):
            with self.assertRaises(ValueError):
                SceneSpec(**kwargs).validate()


if __name__ == '__main__':
    unittest.main()

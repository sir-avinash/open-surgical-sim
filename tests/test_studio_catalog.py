import unittest
from surgical_sim.assets import asset_path
from surgical_sim.studio import catalog


class CatalogTests(unittest.TestCase):
    def test_materials_are_physical(self):
        for key, m in catalog.MATERIALS.items():
            self.assertEqual(key, m.key)
            if key == 'rigid':
                self.assertEqual(m.young, 0.)
                continue
            self.assertGreater(m.young, 0.)
            self.assertTrue(-1 < m.poisson < .5)
            self.assertGreaterEqual(m.yield_stretch, 0.)
            self.assertTrue(m.tear_stretch == 0. or m.tear_stretch > 1.)
        self.assertGreater(catalog.MATERIALS['membrane'].tear_stretch, 1.)
        self.assertGreater(catalog.MATERIALS['dough'].yield_stretch, 0.)
        self.assertEqual(catalog.MATERIALS['tissue'].tear_stretch, 0.)

    def test_every_urdf_asset_exists_in_its_pinned_cache(self):
        for key, a in catalog.ASSETS.items():
            self.assertEqual(key, a.key)
            if a.kind in ('urdf', 'mesh'):
                self.assertTrue(asset_path(a.path, a.source).is_file(), key)
            else:
                self.assertTrue(a.size and all(s > 0 for s in a.size), key)
            if a.deformable:
                self.assertIn(a.default_material, catalog.MATERIALS)
                self.assertNotEqual(a.default_material, 'rigid')

    def test_presets_reference_valid_choices_and_fit_the_slots(self):
        for name, entries in catalog.SCENES.items():
            self.assertLessEqual(len(entries), catalog.SLOTS, name)
            for key, material, x, y, *rest in entries:
                self.assertIn(key, catalog.ASSETS)
                self.assertIn(material, catalog.MATERIALS)
                if material != 'rigid':
                    self.assertTrue(catalog.ASSETS[key].deformable, f'{name}: {key}')
                self.assertTrue(abs(x) <= .3 and abs(y) <= .3)
                if rest:
                    self.assertIn(rest[0], ('none', 'left', 'right', 'both'))
        self.assertIn(catalog.DEFAULT_SCENE, catalog.SCENES)

    def test_instruments_and_scopes_are_selectable(self):
        self.assertIn('needle_driver', catalog.INSTRUMENTS)
        self.assertTrue(catalog.INSTRUMENTS['probe'].jaw_locked)
        self.assertEqual({s.ecm_body for s in catalog.SCOPES.values()}, {True, False})
        self.assertTrue(any(s.tilt_deg for s in catalog.SCOPES.values()))


if __name__ == '__main__':
    unittest.main()

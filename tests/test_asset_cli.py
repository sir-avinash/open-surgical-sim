import contextlib
import io
import json
import unittest
from unittest.mock import patch
from surgical_sim.cli import main


class AssetCliTests(unittest.TestCase):
    def test_bad_revision_reports_failure_and_skips_its_models(self):
        out=io.StringIO()
        def verify(source):
            return {'source':source,'passed':source=='main','files':1,
                    'errors':[] if source=='main' else ['bad.urdf']}
        with patch('sys.argv',['surgical-sim','assets']),patch('surgical_sim.assets.verify',side_effect=verify),patch('surgical_sim.assets.inventory',return_value=[{'path':'ok.urdf'}]) as inventory,contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as error:main()
        self.assertEqual(error.exception.code,1)
        inventory.assert_called_once_with('main')
        result=json.loads(out.getvalue())
        self.assertTrue(result['dev']['inventory_skipped'])
        self.assertEqual(result['dev']['verification']['errors'],['bad.urdf'])
        self.assertEqual(result['dev']['models'],[])
        self.assertFalse(result['main']['inventory_skipped'])

    def test_valid_revisions_enumerate_models_and_succeed(self):
        out=io.StringIO()
        with patch('sys.argv',['surgical-sim','assets']),patch('surgical_sim.assets.verify',return_value={'passed':True}),patch('surgical_sim.assets.inventory',return_value=[]) as inventory,contextlib.redirect_stdout(out):
            main()
        self.assertEqual([c.args for c in inventory.call_args_list],[('main',),('dev',)])
        self.assertTrue(all(not row['inventory_skipped'] for row in json.loads(out.getvalue()).values()))

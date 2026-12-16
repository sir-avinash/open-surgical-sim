import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch
from surgical_sim import cli
from surgical_sim.envs import RUNTIMES,DEV_RUNTIMES


class TasksFallbackTests(unittest.TestCase):
    def test_tasks_lists_registered_runtimes_without_source_reference(self):
        out,err=io.StringIO(),io.StringIO()
        with patch('surgical_sim.tasks.catalog.catalog',side_effect=FileNotFoundError('no reference')),\
             patch.object(sys,'argv',['surgical-sim','tasks']),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            cli.main()
        rows=json.loads(out.getvalue())
        self.assertEqual(len(rows),len(RUNTIMES)+len(DEV_RUNTIMES))
        self.assertIn('NeedleReach-v0',{row['id'] for row in rows})
        self.assertIn('not found',err.getvalue())

    def test_families_option_uses_the_same_fallback(self):
        out=io.StringIO()
        with patch('surgical_sim.tasks.catalog.family_catalog',side_effect=FileNotFoundError('no reference')),\
             patch.object(sys,'argv',['surgical-sim','tasks','--families']),contextlib.redirect_stdout(out),\
             contextlib.redirect_stderr(io.StringIO()):
            cli.main()
        self.assertTrue(json.loads(out.getvalue()))


if __name__=='__main__':unittest.main()

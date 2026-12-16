"""Manual tissue entry-point dispatch without starting the renderer."""
import contextlib
import io
import unittest
from unittest.mock import patch
from surgical_sim.cli import main
from surgical_sim.dev_tissue_app import main as tissue_main


class TissueCliTests(unittest.TestCase):
    def test_forwards_manual_controls_and_render_options(self):
        args=['--interactive','--seed','7','--frames','2','--device','cpu','--video','--deformation-colors','--output','run']
        with patch('sys.argv',['surgical-sim','tissue',*args]),patch('surgical_sim.dev_tissue_app.main') as app:
            main()
        app.assert_called_once_with(args)

    def test_nested_help_describes_tissue_without_starting_isaac(self):
        output=io.StringIO()
        with patch('sys.argv',['surgical-sim','tissue','--help']),contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as error:main()
        self.assertEqual(error.exception.code,0)
        self.assertIn('usage: surgical-sim tissue',output.getvalue())
        self.assertIn('--deformation-colors',output.getvalue())
        self.assertIn('--interactive',output.getvalue())

    def test_tissue_rejects_unknown_options(self):
        with patch('sys.argv',['surgical-sim','tissue','--unknown-option']),contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:main()
        self.assertEqual(error.exception.code,2)

    def test_old_script_keeps_public_entry_points(self):
        import scripts.run_dev_tissue as old
        import surgical_sim.dev_tissue_app as current
        self.assertIs(old.main,current.main);self.assertIs(old.run,current.run)

    def test_invalid_headless_budget_rejected_before_app_start(self):
        for args in (['--frames','0'],['--frames','-1'],['--seed','-1'],['--seed',str(2**32)]):
            with self.subTest(args=args),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:tissue_main(args)
                self.assertEqual(error.exception.code,2)


if __name__=='__main__':unittest.main()

"""Optional dependencies: `hdf5plugin` is needed only by the LeWAM adapter, so it is an extra (`vantage[lewam]`) and its import is guarded."""
import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def pyproject():
    with open(os.path.join(ROOT, 'vantage', 'pyproject.toml'), 'rb') as fh:
        return tomllib.load(fh)


class Declared(unittest.TestCase):
    def test_hdf5plugin_is_an_extra_not_a_hard_dependency(self):
        project = pyproject()['project']
        names = lambda deps: {d.split('[')[0].split('>')[0].split('=')[0].split('<')[0].strip().lower() for d in deps}
        self.assertNotIn('hdf5plugin', names(project['dependencies']))
        self.assertIn('hdf5plugin', names(project['optional-dependencies']['lewam']))
        self.assertIn('h5py', names(project['dependencies']))                  # the dataset itself needs h5py only

    def test_dataset_files_use_gzip_not_a_plugin_filter(self):
        with open(os.path.join(ROOT, 'vantage', 'dataset', 'assemble.py')) as fh:
            text = fh.read()
        self.assertIn("compression='gzip'", text)
        self.assertNotIn('hdf5plugin', text)

    def test_the_only_import_is_guarded_inside_the_lewam_adapter(self):
        found = []
        for base, dirs, files in os.walk(os.path.join(ROOT, 'vantage')):
            dirs[:] = [d for d in dirs if d not in ('__pycache__', 'tests', 'docs')]
            for name in files:
                if not name.endswith('.py'):
                    continue
                path = os.path.join(base, name)
                with open(path) as fh:
                    tree = ast.parse(fh.read())
                for fn in ast.walk(tree):
                    if isinstance(fn, ast.FunctionDef):
                        for node in ast.walk(fn):
                            if isinstance(node, ast.Try) and any(isinstance(n, ast.Import) and any(a.name == 'hdf5plugin' for a in n.names) for n in node.body):
                                handled = [h.type.id for h in node.handlers if isinstance(h.type, ast.Name)]
                                found.append((os.path.relpath(path, ROOT), fn.name, handled))
                for node in tree.body:                                          # a module-level import would make the extra mandatory
                    if isinstance(node, ast.Import):
                        self.assertNotIn('hdf5plugin', [a.name for a in node.names], path)
        self.assertEqual(found, [(os.path.join('vantage', 'dataset', 'loader.py'), '_import_lewam', ['ImportError'])])


class GuardedImport(unittest.TestCase):
    """`to_trajectory_dataset` -> `_import_lewam` against a stand-in LeWAM checkout whose datasets module imports hdf5plugin like the real one."""
    def run_import(self, hdf5plugin_available):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, 'lewam', 'train'))
            for f in ('lewam/__init__.py', 'lewam/train/__init__.py'):
                open(os.path.join(root, f), 'w').close()
            with open(os.path.join(root, 'lewam', 'train', 'datasets.py'), 'w') as fh:
                fh.write('import hdf5plugin  # noqa\nMARK = "stand-in"\n')
            code = textwrap.dedent(f"""
                import sys
                {'' if hdf5plugin_available else "sys.modules['hdf5plugin'] = None  # an import raises ImportError, as when the package is missing"}
                from vantage.dataset import loader
                lw = loader._import_lewam()
                print(lw.MARK, type(sys.modules['hdf5plugin']).__name__)
            """)
            env = {**os.environ, 'LEWAM_ROOT': root, 'PYTHONPATH': os.pathsep.join(filter(None, [ROOT, os.environ.get('PYTHONPATH', '')]))}
            return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=root)

    def test_without_hdf5plugin_a_stand_in_satisfies_the_checkout_import(self):
        r = self.run_import(False)
        self.assertEqual(r.returncode, 0, r.stderr[-500:]); self.assertEqual(r.stdout.split(), ['stand-in', 'module'])

    def test_with_hdf5plugin_installed_the_real_package_is_used(self):
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            self.skipTest('hdf5plugin is not installed')
        r = self.run_import(True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:]); self.assertEqual(r.stdout.split()[0], 'stand-in')

    def test_a_missing_checkout_is_reported_without_touching_hdf5plugin(self):
        code = "import os; os.environ.pop('LEWAM_ROOT', None)\nfrom vantage.dataset import loader\ntry:\n    loader._import_lewam()\nexcept RuntimeError as e:\n    print('LEWAM_ROOT' in str(e))"
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [ROOT, os.environ.get('PYTHONPATH', '')]))}
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
        self.assertEqual(r.stdout.strip(), 'True', r.stderr[-300:])


if __name__ == '__main__':
    unittest.main()

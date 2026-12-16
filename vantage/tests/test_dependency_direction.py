"""Dependency direction: surgical_sim never imports vantage; vantage reaches into surgical_sim only through public names."""
import ast
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def python_files(*parts):
    base = os.path.join(ROOT, *parts)
    for d, dirs, files in os.walk(base):
        dirs[:] = [x for x in dirs if x not in ('__pycache__', '.git', 'cache', 'tests', 'fixtures')]
        for f in files:
            if f.endswith('.py'):
                yield os.path.join(d, f)


def parse(path):
    with open(path) as fh:
        return ast.parse(fh.read(), path)


def imports(tree):
    """Yield (module, [names]) for every import statement at any nesting depth (relative imports are skipped)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, []
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module, [a.name for a in node.names]


def top_level_names(path):
    names = set()
    for node in parse(path).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add((a.asname or a.name).split('.')[0])
        elif isinstance(node, (ast.If, ast.Try)):
            for n in ast.walk(node):
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    names.add(n.name)
                elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    names.add(n.id)
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    for a in n.names:
                        names.add((a.asname or a.name).split('.')[0])
    return names


def module_path(dotted):
    rel = os.path.join(ROOT, *dotted.split('.'))
    for candidate in (rel + '.py', os.path.join(rel, '__init__.py')):
        if os.path.exists(candidate):
            return candidate
    return None


class SurgicalSimDoesNotImportVantage(unittest.TestCase):
    def test_no_import_statement_names_vantage(self):
        offenders = []
        for folder in ('surgical_sim', 'scripts', 'examples'):
            for path in python_files(folder):
                for module, _ in imports(parse(path)):
                    if module.split('.')[0] == 'vantage':
                        offenders.append(f'{os.path.relpath(path, ROOT)}: {module}')
        self.assertEqual(offenders, [])

    def test_no_dynamic_import_of_vantage(self):
        offenders = []
        for path in python_files('surgical_sim'):
            with open(path) as fh:
                text = fh.read()
            for needle in ("import_module('vantage", 'import_module("vantage', "__import__('vantage", '__import__("vantage'):
                if needle in text:
                    offenders.append(os.path.relpath(path, ROOT))
        self.assertEqual(offenders, [])

    def test_importing_the_simulator_does_not_load_vantage(self):
        code = ("import sys, surgical_sim, surgical_sim.envs, surgical_sim.cli; "
                "print([m for m in sys.modules if m.split('.')[0] == 'vantage'])")
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
        self.assertEqual(out, '[]')

    def test_root_pyproject_does_not_package_vantage(self):
        with open(os.path.join(ROOT, 'pyproject.toml')) as fh:
            text = fh.read()
        self.assertIn('include = ["surgical_sim*"]', text)
        self.assertNotIn('vantage', text)

    def test_no_vantage_code_under_surgical_sim(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, 'surgical_sim', 'vantage')))
        for name in ('presentation', 'smooth_skin', 'grape_peel_view'):
            self.assertFalse(os.path.exists(os.path.join(ROOT, 'surgical_sim', 'rendering', name + '.py')), name)


class VantageUsesPublicNames(unittest.TestCase):
    def collect(self):
        rows = []
        for path in python_files('vantage'):
            for module, names in imports(parse(path)):
                if module.split('.')[0] == 'surgical_sim':
                    rows.append((os.path.relpath(path, ROOT), module, names))
        return rows

    def test_there_are_imports_to_check(self):
        self.assertGreater(len(self.collect()), 30)

    def test_no_private_module_or_name_is_imported(self):
        private = []
        for path, module, names in self.collect():
            parts = module.split('.')
            if any(p.startswith('_') for p in parts[1:]):
                private.append(f'{path}: module {module}')
            private += [f'{path}: {module}.{n}' for n in names if n.startswith('_') and not n.startswith('__')]
        self.assertEqual(private, [])

    def test_every_imported_module_and_name_exists(self):
        missing = []
        for path, module, names in self.collect():
            target = module_path(module)
            if target is None:
                missing.append(f'{path}: no module {module}')
                continue
            defined = top_level_names(target)
            for n in names:
                if n == '*' or n in defined or module_path(f'{module}.{n}'):
                    continue
                missing.append(f'{path}: {module} has no {n}')
        self.assertEqual(missing, [])

    def test_every_vantage_import_resolves_including_function_local_ones(self):
        missing = []
        for path in python_files('vantage'):
            for module, names in imports(parse(path)):
                if module.split('.')[0] != 'vantage':
                    continue
                target = module_path(module)
                if target is None:
                    missing.append(f'{os.path.relpath(path, ROOT)}: no module {module}')
                    continue
                defined = top_level_names(target)
                for n in names:
                    if n != '*' and n not in defined and not module_path(f'{module}.{n}'):
                        missing.append(f'{os.path.relpath(path, ROOT)}: {module} has no {n}')
        self.assertEqual(missing, [])

    def test_vantage_never_imports_its_own_tests_or_scripts_from_library_code(self):
        offenders = []
        for folder in ('tasks', 'oracles', 'rendering', 'validation', 'dataset', 'visuomotor'):
            for path in python_files('vantage', folder):
                for module, _ in imports(parse(path)):
                    if module.startswith('vantage.scripts') or module.startswith('vantage.tests'):
                        offenders.append(f'{os.path.relpath(path, ROOT)}: {module}')
        self.assertEqual(offenders, [])


if __name__ == '__main__':
    unittest.main()

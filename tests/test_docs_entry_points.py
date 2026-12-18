"""The public docs name real entry points: task ids, modules, classes, scripts and CLI commands.

Names are checked by parsing source files (no heavy imports), so the check runs anywhere.
"""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / 'README.md'] + [ROOT / 'docs' / f'{name}.md' for name in
        ('getting-started', 'tasks', 'architecture', 'learning', 'studio', 'extending')]


def defined_names(path):
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split('.')[0] for a in node.names)
    return names


def module_file(dotted):
    base = ROOT.joinpath(*dotted.split('.'))
    if base.with_suffix('.py').is_file():
        return base.with_suffix('.py')
    if (base / '__init__.py').is_file():
        return base / '__init__.py'
    return None


def blocks(text):
    return re.findall(r'```python\n(.*?)```', text, re.S)


class DocsEntryPointTests(unittest.TestCase):
    def test_python_snippet_imports_resolve(self):
        lazy = {'make', 'register_gymnasium'}
        checked = 0
        for doc in DOCS:
            for block in blocks(doc.read_text()):
                for module, names in re.findall(r'^from (surgical_sim[\w.]*) import ([^\n(]+(?:\([^)]*\))?)', block, re.M):
                    names = [n.strip() for n in names.strip('() \n').replace('\n', ' ').split(',') if n.strip()]
                    path = module_file(module)
                    self.assertIsNotNone(path, f'{doc.name}: no module {module}')
                    known = defined_names(path)
                    for name in names:
                        name = name.split(' as ')[0].strip()
                        if module == 'surgical_sim' and name in lazy:
                            continue
                        sub = module_file(f'{module}.{name}')
                        self.assertTrue(name in known or sub is not None, f'{doc.name}: {module} has no {name}')
                        checked += 1
        self.assertGreater(checked, 3)

    def test_package_map_names_exist(self):
        text = (ROOT / 'docs/architecture.md').read_text()
        rows = re.findall(r'^\| `(surgical_sim[\w.]*)` \|[^|]*\|([^|]*)\|$', text, re.M)
        self.assertGreaterEqual(len(rows), 8)
        for package, cell in rows:
            directory = ROOT.joinpath(*package.split('.'))
            files = list(directory.rglob('*.py')) if directory.is_dir() else [module_file(package)]
            known = set().union(*(defined_names(f) for f in files if f))
            for token in re.findall(r'`([^`]+)`', cell):
                parts = token.split('.')
                if module_file(package + '.' + token) is not None:
                    continue
                if not re.fullmatch(r'[\w.]+', token) or token == 'surgical_sim.cli':
                    continue
                if len(parts) > 1 and module_file(package + '.' + parts[0]) is not None:
                    self.assertIn(parts[-1], defined_names(module_file(package + '.' + parts[0])), f'{package}: {token}')
                else:
                    self.assertIn(parts[-1], known, f'{package}: {token}')

    def test_stretch_break_snippet_runs_and_prints_what_the_docs_say(self):
        import contextlib
        import io
        text = (ROOT / 'docs/architecture.md').read_text()
        block = next(b for b in blocks(text) if 'stretch_break' in b)
        import warp as wp
        wp.config.quiet = True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(block, 'architecture.md', 'exec'), {})
        printed = block.split('# ')[-1].split('\n')[0]
        strip = lambda t: t.replace('[', ' ').replace(']', ' ').split()
        self.assertEqual(strip(out.getvalue()), strip(printed))

    def test_task_ids_match_the_registry(self):
        from surgical_sim.envs import DEV_RUNTIMES, RUNTIMES
        listed = set(re.findall(r'^\| `([A-Za-z]+-v0)` \|', (ROOT / 'docs/tasks.md').read_text(), re.M))
        registered = set(RUNTIMES) | set(DEV_RUNTIMES)
        self.assertEqual(listed, registered)

    def test_scripts_examples_and_cli_commands_exist(self):
        cli = (ROOT / 'surgical_sim/cli.py').read_text()
        commands = set(re.findall(r"'([a-z-]+)'", re.search(r'commands=\[(.*?)\]', cli, re.S).group(1)))
        for doc in DOCS:
            text = doc.read_text()
            for path in re.findall(r'(?<![\w/.-])((?:scripts|examples|licenses)/[\w./-]*\w)', text):
                if path.endswith(('/', '*')) or '<' in path or path.startswith('examples/ThirdPartyLibs'):
                    continue
                self.assertTrue((ROOT / path).exists(), f'{doc.name}: missing {path}')
            for module in re.findall(r'(?:python -m |SIM_MODULE=)(scripts\.\w+)', text):
                self.assertTrue((ROOT / (module.replace('.', '/') + '.py')).is_file(), f'{doc.name}: missing {module}')
            for command in re.findall(r'(?<![\w-])surgical-sim ([a-z-]+)', text):
                if command in ('--help',):
                    continue
                self.assertIn(command, commands, f'{doc.name}: unknown command {command}')

    def test_extras_named_in_the_docs_are_declared(self):
        import tomllib
        extras = set(tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['optional-dependencies'])
        for doc in DOCS:
            for extra in re.findall(r'pip install -e [\'"]?\.\[([\w,-]+)\]', doc.read_text()):
                for name in extra.split(','):
                    self.assertIn(name, extras, f'{doc.name}: extra {name}')


if __name__ == '__main__':
    unittest.main()

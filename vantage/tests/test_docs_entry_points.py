"""Names, commands, links and images in the vantage docs and the landing README exist."""
import ast
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOC_FILES = ['README.md', 'docs/vantage.md'] + [os.path.join('vantage', 'README.md')] + \
    [os.path.join('vantage', 'docs', f) for f in sorted(os.listdir(os.path.join(ROOT, 'vantage', 'docs'))) if f.endswith('.md')]


def read(rel):
    with open(os.path.join(ROOT, rel)) as fh:
        return fh.read()


def module_file(dotted):
    base = os.path.join(ROOT, *dotted.split('.'))
    for cand in (base + '.py', os.path.join(base, '__init__.py')):
        if os.path.isfile(cand):
            return cand
    return None


def defined(path):
    names = set()
    with open(path) as handle:
        body = ast.parse(handle.read()).body
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split('.')[0] for a in node.names)
    return names


class Docs(unittest.TestCase):
    def test_docs_exist(self):
        self.assertGreaterEqual(len(DOC_FILES), 6)

    def test_python_snippets_import_real_names(self):
        checked = 0
        for doc in DOC_FILES:
            for block in re.findall(r'```python\n(.*?)```', read(doc), re.S):
                for module, names in re.findall(r'^from ((?:vantage|surgical_sim)[\w.]*) import ([^\n(]+)', block, re.M):
                    path = module_file(module)
                    self.assertIsNotNone(path, f'{doc}: no module {module}')
                    for name in [n.strip().split(' as ')[0] for n in names.split(',')]:
                        self.assertTrue(name in defined(path) or module_file(f'{module}.{name}'), f'{doc}: {module} has no {name}')
                        checked += 1
        self.assertGreaterEqual(checked, 3)

    def test_dotted_names_in_backticks_resolve(self):
        checked = 0
        for doc in DOC_FILES:
            for token in re.findall(r'`(vantage(?:\.\w+)+)`', read(doc)):
                parts = token.split('.')
                for cut in range(len(parts), 0, -1):
                    path = module_file('.'.join(parts[:cut]))
                    if path:
                        rest = parts[cut:]
                        self.assertTrue(not rest or rest[0] in defined(path), f'{doc}: {token}')
                        break
                else:
                    self.fail(f'{doc}: {token}')
                checked += 1
        self.assertGreater(checked, 10)

    def test_python_dash_m_commands_exist(self):
        from vantage import __main__ as entry
        commands = entry.available()
        for doc in DOC_FILES:
            text = read(doc)
            for module in re.findall(r'python -m (vantage\.[\w.]+)', text):
                self.assertTrue(module_file(module), f'{doc}: {module}')
            for cmd in re.findall(r'python -m vantage ([a-z]+)\b', text):
                self.assertIn(cmd, commands, f'{doc}: python -m vantage {cmd}')

    def test_documented_task_names_are_registered(self):
        from vantage.tasks.registry import TASK_NAMES
        for doc in DOC_FILES:
            for name in re.findall(r'--task ([a-z]+)', read(doc)):
                self.assertIn(name, TASK_NAMES, doc)
        text = read('vantage/docs/tasks.md')
        rows = re.findall(r'^\| `(\w+)` \| `\w+`', text, re.M)
        self.assertEqual(sorted(rows), sorted(TASK_NAMES))

    def test_status_tables_agree_with_the_registry_causality_text(self):
        from vantage.tasks.registry import CAUSALITY, TASK_NAMES
        for doc, column in (('vantage/docs/tasks.md', 3), ('README.md', 3)):
            section = read(doc)
            section = section[section.index('| name |') if doc == 'README.md' else section.index('| task | oracle gate'):]
            for name in TASK_NAMES:
                row = next(l for l in section.splitlines() if l.startswith(f'| `{name}` |'))
                cell = row.split('|')[column + 1].lower()
                self.assertIn('proxy' if 'proxy' in CAUSALITY[name] else 'weld-assisted', cell, f'{doc}: {name}')

    def test_relative_links_and_images_exist(self):
        missing = []
        for doc in DOC_FILES:
            base = os.path.dirname(os.path.join(ROOT, doc))
            text = read(doc)
            targets = re.findall(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', text) + re.findall(r'<img src="([^"]+)"', text)
            for t in targets:
                if t.startswith(('http://', 'https://', 'mailto:')):
                    continue
                if not os.path.exists(os.path.normpath(os.path.join(base, t))):
                    missing.append(f'{doc}: {t}')
        self.assertEqual(missing, [])

    def test_every_image_has_alt_text(self):
        for doc in DOC_FILES:
            text = read(doc)
            for alt in re.findall(r'!\[([^\]]*)\]\(', text):
                self.assertTrue(alt.strip(), doc)
            for tag in re.findall(r'<img [^>]*>', text):
                self.assertRegex(tag, r'alt="[^"]{20,}"', doc)

    def test_media_sizes(self):
        total = 0
        for d, _, files in os.walk(os.path.join(ROOT, 'vantage', 'docs', 'media')):
            for f in files:
                size = os.path.getsize(os.path.join(d, f))
                total += size
                self.assertLess(size, 4_000_000, f)
        self.assertLess(total, 12_000_000)

    def test_public_text_has_no_development_log_voice(self):
        banned = re.compile(r'\b(Stage [A-Z0-9]|the user said|we found|locally measured|v3b)\b')
        for doc in DOC_FILES:
            self.assertIsNone(banned.search(read(doc)), doc)


if __name__ == '__main__':
    unittest.main()

"""Command-line tools: every recorder and the visuomotor runner accept --help, and every command line shown in the docs uses only options
the tool really has. `VANTAGE_SLOW=1` adds a recording of a short clip where Isaac Sim and a GPU are available."""
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SLOW = os.environ.get('VANTAGE_SLOW') == '1'
RECORDERS = ['record_peg_gentle', 'record_bipeg_gentle', 'record_pick_place_gentle', 'record_needle_pick_centre',
             'record_needle_regrasp_blunt_tipup', 'record_needle_rings_targets', 'record_grape_peel']
TOOLS = RECORDERS + ['vm_run', 'run_episode', 'make_gif', 'check_needle_rings_targets', 'vm_eval_perception']
DOCS = ['README.md', 'docs/vantage.md', 'vantage/README.md'] + [f'vantage/docs/{f}' for f in sorted(os.listdir(os.path.join(ROOT, 'vantage', 'docs'))) if f.endswith('.md')]
_HELP = {}


def read(rel):
    with open(os.path.join(ROOT, rel)) as fh:
        return fh.read()


def help_text(module, *sub):
    key = (module, sub)
    if key not in _HELP:
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [ROOT, os.environ.get('PYTHONPATH', '')]))}
        r = subprocess.run([sys.executable, '-m', module, *sub, '--help'], capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
        _HELP[key] = (r.returncode, r.stdout, r.stderr)
    return _HELP[key]


def documented_commands():
    """(module, subcommand-or-None, [flags]) for every `python -m vantage...` command line in the docs (continuation lines joined)."""
    out = []
    for doc in DOCS:
        lines, inside, text = [], False, read(doc).replace('\\\n', ' ')
        for line in text.splitlines():
            if line.startswith('```'):
                inside = not inside
            elif inside:
                lines.append(line)
        for line in lines:
            line = line.split('#')[0].strip()
            m = re.match(r'(?:\w+=\S+\s+)*python3? -m (vantage(?:\.[\w.]+)?)\s*(.*)$', line)
            if not m:
                continue
            module, rest = m.group(1), shlex.split(m.group(2))
            if module == 'vantage':
                from vantage import __main__ as entry
                commands = entry.available()
                if not rest or rest[0] not in commands:
                    continue
                module, rest = commands[rest[0]][0], rest[1:]
            sub = rest[0] if rest and not rest[0].startswith('-') and module.endswith('record_needle_rings_targets') else None
            out.append((doc, module, sub, [t.split('=')[0] for t in rest if t.startswith('--')]))
    return out


class Help(unittest.TestCase):
    def test_every_tool_prints_help_without_starting_the_simulator(self):
        for name in TOOLS:
            module = f'vantage.scripts.{name}'
            self.assertIsNotNone(importlib.util.find_spec(module), module)
            sub = ('points',) if name == 'record_needle_rings_targets' else ()
            code, out, err = help_text(module, *sub)
            self.assertEqual(code, 0, f'{module}: {err[-300:]}')
            self.assertIn('usage:', out, module)
            self.assertNotIn('Simulation App', out + err, module)

    def test_documented_options_of_each_recorder_exist(self):
        required = {'record_peg_gentle': ['--seed', '--video', '--max-steps'], 'record_bipeg_gentle': ['--seed', '--video', '--montage', '--max-steps'],
                    'record_pick_place_gentle': ['--seed', '--video', '--marks', '--post'], 'record_needle_pick_centre': ['--pose', '--seed', '--video', '--montage', '--start-png'],
                    'record_needle_regrasp_blunt_tipup': ['--seed', '--out', '--marks'], 'record_grape_peel': ['--seed', '--video', '--surface', '--max-steps', '--no-video'],
                    'vm_run': ['--seeds', '--out', '--video', '--record', '--env-kw', '--max-steps', '--inject-pick-offset']}
        for name, flags in required.items():
            out = help_text(f'vantage.scripts.{name}')[1]
            for f in flags:
                self.assertIn(f, out, f'{name} lost {f}')

    def test_rings_recorder_has_its_three_subcommands_with_the_documented_options(self):
        module = 'vantage.scripts.record_needle_rings_targets'
        for sub, flags in (('points', ['--seeds', '--out']), ('record', ['--seed', '--camera-points', '--frames', '--report']),
                           ('grid', ['--dirs', '--reports', '--out', '--still'])):
            code, out, err = help_text(module, sub)
            self.assertEqual(code, 0, err[-300:])
            for f in flags:
                self.assertIn(f, out, f'{sub} lost {f}')

    def test_every_command_line_in_the_docs_uses_options_its_tool_has(self):
        commands = documented_commands()
        self.assertGreaterEqual(len(commands), 10)
        missing = []
        for doc, module, sub, flags in commands:
            if not importlib.util.find_spec(module):
                missing.append(f'{doc}: no module {module}')
                continue
            code, out, err = help_text(module, *([sub] if sub else []))
            if code != 0:
                missing.append(f'{doc}: {module} --help failed')
                continue
            missing += [f'{doc}: {module} has no {f}' for f in flags if f not in out]
        self.assertEqual(missing, [])

    def test_the_visuomotor_command_dispatches_to_vm_run(self):
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [ROOT, os.environ.get('PYTHONPATH', '')]))}
        r = subprocess.run([sys.executable, '-m', 'vantage', 'visuomotor', '--help'], capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-300:]); self.assertIn('--seeds', r.stdout)


def isaac_available():
    return importlib.util.find_spec('isaacsim') is not None and shutil.which('nvidia-smi') is not None and \
        subprocess.run(['nvidia-smi'], capture_output=True).returncode == 0


@unittest.skipUnless(SLOW, 'set VANTAGE_SLOW=1 to record a clip')
@unittest.skipUnless(isaac_available(), 'Isaac Sim and a GPU are needed to record')
class RecordsAClip(unittest.TestCase):
    """Runs a recorder for a few environment steps and checks that a readable video with the expected number of frames comes out."""
    def test_peg_recorder_writes_a_short_clip(self):
        import cv2
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [ROOT, os.environ.get('PYTHONPATH', '')])), 'OMNI_KIT_ACCEPT_EULA': os.environ.get('OMNI_KIT_ACCEPT_EULA', '')}
        with tempfile.TemporaryDirectory() as out:
            video = os.path.join(out, 'clip.mp4')
            r = subprocess.run([sys.executable, '-m', 'vantage.scripts.record_peg_gentle', '--seed', '0', '--video', video, '--max-steps', '8'],
                               capture_output=True, text=True, cwd=ROOT, env=env, timeout=900)
            self.assertEqual(r.returncode, 0, r.stdout[-500:] + r.stderr[-500:])
            self.assertTrue(os.path.getsize(video) > 10_000)
            cap = cv2.VideoCapture(video)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
            self.assertEqual(frames, 9)                       # the first frame plus one per environment step
            self.assertAlmostEqual(frames / fps, 1.8, delta=.3)


if __name__ == '__main__':
    unittest.main()

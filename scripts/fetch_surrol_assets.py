"""Download exact pinned asset revisions and verify their committed SHA-256 inventory."""
import json
import subprocess
import tempfile
from pathlib import Path
from surgical_sim.assets import ROOT, verify

def main():
    lock = json.loads((ROOT / 'assets/surrol.lock.json').read_text())
    with tempfile.TemporaryDirectory(prefix='surrol-fetch-') as folder:
        for name in ('main', 'dev'):
            if verify(name)['passed']:
                print(f'{name}: verified local cache')
                continue
            repo = Path(folder) / name
            subprocess.run(['git', 'init', str(repo)], check=True)
            subprocess.run(['git', '-C', str(repo), 'fetch', '--depth=1', lock['repository'], lock['sources'][name]], check=True)
            subprocess.run(['git', '-C', str(repo), 'checkout', 'FETCH_HEAD', '--', 'surrol/assets'], check=True)
            import shutil
            shutil.copytree(repo / 'surrol/assets', ROOT / 'assets/cache/surrol' / name / 'assets', dirs_exist_ok=True)
            report = verify(name)
            if not report['passed']:
                raise RuntimeError(report)
            print(f'{name}: {report["files"]} verified assets')

if __name__ == '__main__':
    main()

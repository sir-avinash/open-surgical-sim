"""Pinned SurRoL assets; hashes are checked before using external data."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

def asset_root(source='main'):
    if source not in ('main', 'dev'):
        raise ValueError(f'Unknown SurRoL asset source: {source}')
    return ROOT / 'assets/cache/surrol' / source / 'assets'

def asset_path(relative, source='main'):
    root = asset_root(source).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Asset path escapes catalog')
    if not path.is_file():
        raise FileNotFoundError(f'{path}; run python -m scripts.fetch_surrol_assets')
    return path

def verify(source='main'):
    manifest = json.loads((ROOT / f'assets/surrol-{source}-assets.json').read_text())
    base = asset_root(source).parent
    errors = []
    for row in manifest:
        p = base / row['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
            errors.append(row['path'])
    return {'source': source, 'files': len(manifest), 'passed': not errors, 'errors': errors}

def inventory(source='main'):
    """Enumerate URDF models, preserving link/joint/mesh paths and limits."""
    result = []
    root = asset_root(source)
    for path in sorted(root.rglob('*.urdf')):
        tree = ET.parse(path).getroot()
        meshes = []
        for elem in tree.findall('.//mesh'):
            name = elem.attrib['filename']
            resolved = (path.parent / name).resolve()
            meshes.append({'path': name, 'exists': resolved.is_file(), 'scale': elem.get('scale', '1 1 1')})
        joints = [{'name': j.get('name'), 'type': j.get('type'),
                   'limits': j.find('limit').attrib if j.find('limit') is not None else {}}
                  for j in tree.findall('joint')]
        result.append({'path': path.relative_to(root).as_posix(), 'links': len(tree.findall('link')),
                       'joints': joints, 'meshes': meshes})
    return result

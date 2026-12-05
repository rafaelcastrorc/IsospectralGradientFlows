"""Build from a short temporary path for Windows compatibility."""
import os
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from _bootstrap import ROOT, extended
from setuptools.build_meta import build_wheel


def main():
    with tempfile.TemporaryDirectory(prefix='gi_') as folder:
        work = Path(folder)
        for name in ('pyproject.toml', 'README.md'):
            shutil.copyfile(extended(ROOT / name), work / name)
        shutil.copytree(extended(ROOT / 'src'), work / 'src',
            ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
        # Package a generated view of main's canonical notebook definitions.
        # There is no separately maintained Python implementation of these cells.
        notebook_path = ROOT / 'Learned_Isospectral_Flows_Research_Template.ipynb'
        notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
        identity = json.loads((ROOT / 'integration_checks/reference_identity.json').read_text())
        cells = []
        for key, digest in identity['protected_cells'].items():
            index = int(key)
            cell = notebook['cells'][index]
            source = ''.join(cell['source'])
            if hashlib.sha256(source.encode()).hexdigest() != digest:
                raise ValueError(f'Canonical main notebook cell changed: {index}')
            cells.append(dict(cell_type='code', id=cell.get('id'),
                source=cell['source'], metadata={'main_index': index}))
        payload = dict(cells=cells, metadata=dict(
            source_notebook=notebook_path.name, main_commit=identity['main_commit']))
        (work / 'src/gi_methods/_reference_notebook.json').write_text(
            json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        previous = Path.cwd()
        try:
            os.chdir(work)
            name = build_wheel(str(work / 'dist'))
            target = extended(ROOT / 'dist' / name)
            shutil.copyfile(work / 'dist' / name, target)
            print(target)
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    main()

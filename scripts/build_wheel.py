"""Build from a short temporary path for Windows compatibility."""
import os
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

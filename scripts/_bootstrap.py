"""Use checkout packages and optional project-local dependencies."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def extended(path):
    path = Path(path).resolve()
    return Path('\\\\?\\' + str(path)) if os.name == 'nt' and not str(path).startswith('\\\\?\\') else path


for folder in (ROOT / '.deps', ROOT / 'src'):
    sys.path.insert(0, str(extended(folder)))

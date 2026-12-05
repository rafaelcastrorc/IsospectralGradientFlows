"""Install missing scientific packages and the Windows Nauty backend."""
import importlib.util
import os
import subprocess
import sys
from _bootstrap import ROOT


requirements = {'torch': 'torch>=2', 'numpy': 'numpy>=2', 'scipy': 'scipy>=1.13',
    'pandas': 'pandas>=2.2.2', 'networkx': 'networkx>=3', 'igraph': 'igraph==1.0.0',
    'rdkit': 'rdkit==2025.9.3', 'zstandard': 'zstandard==0.25.0'}
if os.name != 'nt':
    requirements['pynauty'] = 'pynauty>=2.8.8'
missing = [package for module, package in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
if os.name == 'nt' and not (ROOT / 'tools/nauty/libnauty-2-9-3.dll').is_file():
    subprocess.check_call([sys.executable, str(ROOT / 'scripts/fetch_nauty.py')])
print('Environment ready. Run scripts/check_methods.py to verify the backends.')

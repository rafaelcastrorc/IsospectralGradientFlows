"""Bind main's notebook definitions; never maintain a second model or trainer.

Notebooks call ``bind_reference(globals())`` after running Sections 2–6. Scripts
load only those declaration cells from the same notebook. A wheel may contain a
build-generated, source-only notebook payload for workers without a checkout.
Neither path executes dependency installation, device setup, data or training.
"""
import ast
import hashlib
import json
import linecache
import os
from pathlib import Path
import threading


NOTEBOOK_NAME = 'Learned_Isospectral_Flows_Research_Template.ipynb'
MAIN_COMMIT = 'adcf123244d2dba8d234d7cfa13d7b25eeb64776'
CANONICAL_CELLS = {
    5: ('c6b5546f', 'a5f7399e1fe6079574373c4636940f751917310fc1726313509ac5ed433bdc18'),
    7: ('3e8fe145', 'ea3c0d95d19bf5881ca3db3797856ffc40e1085d7b94511123fbcbf1cc782b71'),
    9: ('afd47c60', '0b3de9c179e8d3cc5676b4f212974646f5adcee501bf32a5f2b27fd6436825f2'),
    10: ('bbb2d90d', '0c3853e2f4d8d845b9560a358474af6091e7abaa4386f872b46aa4d99a598acf'),
    12: ('4ddfa8ea', 'a36c9554989d4e58f5af15d191baecade158924e04fc6bb6841ae950f8f5666b'),
    14: ('6a4954fe', '642c432f1eefd9eb28812083144bd0080481dcbb35fb21bacdfb5ab0d1675dd5'),
    16: ('48811b6d', 'f52038bb336a152d100604e17a378ebeaf0c1fe29088ae7816162472b96aa9c6'),
    18: ('d54115b5', '35ab06294ebbcc08a465aa32cecb9a8c7dc1c177eb6636a501bda589dd26a512'),
    19: ('cf5f9e98', '0f5833098fe88bd63660ca31c67070c599fd07cffb073899cb852a6bf7a9dc59'),
    21: ('75046f5d', 'd410699d7d4ff39887e6eac4fca935e1d7325a56bcb53207e9bf654b2186c7f9'),
    23: ('0d2d01f8', '4a685ebe14b5c218b27c680f305818e2543ff65749a85ab9940a0ea69e6209a8'),
    25: ('80158d1b', '7fdd291b596d62b66044379a8a78132e83c5d065907b1089916d05421f5fd722'),
    26: ('f8cca727', '7de5437cc7c5aab50117865da1516d84a995f4a6e2d227ebf9c9c0a4c6abe86e'),
}
_namespace = None
_definitions = {}
_source_path = None
_lock = threading.RLock()


def _find_notebook(notebook_path=None):
    explicit = notebook_path or os.environ.get('GI_REFERENCE_NOTEBOOK')
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Canonical reference notebook not found: {path}')
        return path
    candidates = (Path(__file__).resolve().parents[2] / NOTEBOOK_NAME,
        Path.cwd() / NOTEBOOK_NAME, Path(__file__).with_name('_reference_notebook.json'))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError('Provide main\'s research notebook with GI_REFERENCE_NOTEBOOK, '
        'or install the wheel containing its generated reference payload.')


def _declarations(path):
    notebook = json.loads(path.read_text(encoding='utf-8'))
    cells = notebook.get('cells', [])
    by_id = {}
    for cell in cells:
        cell_id = cell.get('id')
        if cell_id in {item[0] for item in CANONICAL_CELLS.values()}:
            if cell_id in by_id:
                raise ValueError(f'Duplicate canonical cell ID: {cell_id}')
            by_id[cell_id] = cell
    selected, names = [], set()
    for index, (cell_id, digest) in CANONICAL_CELLS.items():
        cell = by_id.get(cell_id)
        if cell is None or cell.get('cell_type') != 'code':
            raise ValueError(f'Missing canonical main cell {index} ({cell_id}) in {path}')
        if cell.get('metadata', {}).get('main_index', index) != index:
            raise ValueError(f'Canonical cell index mismatch for {cell_id}')
        source = ''.join(cell['source'])
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise ValueError(f'Canonical main cell {index} changed; review the reference source before use.')
        tree = ast.parse(source)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign)):
                raise ValueError(f'Unexpected executable statement in canonical cell {index}')
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        selected.append((index, source))
    return selected, names


def _safe_imports():
    # Imports used by the declaration cells. Main's device/configuration cell
    # is deliberately not executed. Nauty's fallback is Ronghan's native backend.
    import copy
    import dis
    import functools
    import types
    import weakref
    import importlib.metadata
    import math
    import operator
    import pickle
    import random
    import sys
    import time
    import warnings
    from collections import defaultdict
    from datetime import datetime
    import networkx as nx
    import numpy as np
    import pandas as pd
    import scipy
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from scipy.optimize import linear_sum_assignment
    try:
        import pynauty
    except ModuleNotFoundError as error:
        if error.name != 'pynauty':
            raise
        from . import nauty as pynauty
    scope = locals().copy()
    scope.update(hashlib=hashlib, json=json, os=os, Path=Path)
    return scope


def bind_reference(namespace, notebook_path=None):
    """Use the actual objects already defined by main's notebook cells.

    Rebinding different definitions after first use is rejected: existing model
    instances must not silently retain an earlier backbone or loss function.
    """
    global _namespace, _definitions, _source_path
    with _lock:
        path = _find_notebook(notebook_path)
        _, names = _declarations(path)
        missing = sorted(names - namespace.keys())
        if missing:
            raise ValueError('Run main notebook Sections 2–6 before binding: ' + ', '.join(missing))
        if _namespace is not None:
            if any(namespace[name] is not value for name, value in _definitions.items()):
                raise RuntimeError('Main reference definitions are already in use. Restart the kernel '
                    'and bind its notebook globals before importing the added models.')
            return _namespace
        _namespace = namespace
        _definitions = {name: namespace[name] for name in names}
        _source_path = path
        return _namespace


def load_reference(notebook_path=None):
    """Load verified declaration cells once, without executing notebook workflows."""
    global _namespace, _definitions, _source_path
    with _lock:
        if _namespace is not None:
            if any(_namespace.get(name) is not value for name, value in _definitions.items()):
                raise RuntimeError('A bound main definition changed after first use; restart and bind again.')
            if notebook_path is not None:
                _declarations(_find_notebook(notebook_path))
            return _namespace
        path = _find_notebook(notebook_path)
        selected, names = _declarations(path)
        namespace = dict(__name__=__name__, __builtins__=__builtins__, **_safe_imports())
        for index, source in selected:
            filename = f'{path}::canonical-cell-{index}'
            linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
            exec(compile(source, filename, 'exec'), namespace)
        _namespace, _source_path = namespace, path
        _definitions = {name: namespace[name] for name in names}
        return _namespace


def reference_source_path():
    """Verified source path to pass to a fresh isolated worker."""
    load_reference()
    return _source_path


def reference_identity():
    """Stable canonical identity across checkout, notebook and installed wheel."""
    load_reference()
    # Recheck on disk so edited canonical cells cannot retain a stale test gate.
    _declarations(_source_path)
    return dict(source_notebook=NOTEBOOK_NAME, main_commit=MAIN_COMMIT,
        cells={str(index):dict(id=cell_id, sha256=digest)
               for index, (cell_id, digest) in CANONICAL_CELLS.items()})


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    namespace = load_reference()
    if name not in namespace:
        raise AttributeError(name)
    if name in _definitions and namespace[name] is not _definitions[name]:
        raise RuntimeError('A bound main definition changed after first use; restart and bind again.')
    return namespace[name]

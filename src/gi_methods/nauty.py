"""Nauty adapter: pynauty, or the pinned Windows native library."""
import ctypes as ct
import os
from pathlib import Path
import threading

import numpy as np


class _Stats(ct.Structure):
    _fields_ = [('grpsize1', ct.c_double)] + [(k, ct.c_int) for k in
        ('grpsize2', 'numorbits', 'numgenerators', 'errstatus')] + [
        ('numnodes', ct.c_ulong), ('numbadleaves', ct.c_ulong), ('maxlevel', ct.c_int),
        ('tctotal', ct.c_ulong), ('canupdates', ct.c_ulong), ('invapplics', ct.c_ulong),
        ('invsuccesses', ct.c_ulong), ('invarsuclevel', ct.c_int)]


class _Options(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ('getcanon', 'digraph', 'writeautoms',
        'writemarkers', 'defaultptn', 'cartesian', 'linelength')] + [
        (k, ct.c_void_p) for k in ('outfile', 'userrefproc', 'userautomproc',
        'userlevelproc', 'usernodeproc', 'usercanonproc', 'invarproc')] + [
        (k, ct.c_int) for k in ('tc_level', 'mininvarlevel', 'maxinvarlevel', 'invararg')] + [
        ('dispatch', ct.c_void_p), ('schreier', ct.c_int), ('extra_options', ct.c_void_p)]


class Graph:
    def __init__(self, number_of_vertices, directed=False, adjacency_dict=None):
        if directed:
            raise ValueError('Only undirected graphs are supported.')
        self.n = number_of_vertices
        self.adjacency = adjacency_dict or {}


class NativeNauty:
    Graph = Graph
    __version__ = '2.9.3-native-win32words'

    def __init__(self):
        self._library = None
        self._lock = threading.Lock()

    def _load(self):
        if self._library is None:
            default = Path.cwd() / 'tools' / 'nauty'
            if not default.is_dir():
                default = Path(__file__).resolve().parents[2] / 'tools' / 'nauty'
            root = Path(os.environ.get('GI_NAUTY_DIR', default))
            path = root / 'libnauty-2-9-3.dll'
            if os.name != 'nt' or not path.is_file():
                raise ImportError('Install pynauty, or run scripts/fetch_nauty.py on Windows. Set GI_NAUTY_DIR for a separate install.')
            lib = ct.CDLL(str(path))
            wordp, intp = ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_int)
            lib.densenauty.argtypes = [wordp, intp, intp, intp, ct.POINTER(_Options),
                ct.POINTER(_Stats), ct.c_int, ct.c_int, wordp]
            lib.densenauty.restype = None
            self._library = lib
        return self._library

    def _run(self, graph):
        with self._lock:
            lib = self._load()
            n = graph.n
            m = (n + 31) // 32
            data = (ct.c_uint32 * (n * m))()
            for i, neighbors in graph.adjacency.items():
                for j in neighbors:
                    data[i * m + j // 32] |= 1 << (31 - j % 32)
            lab, ptn, orbits = ((ct.c_int * n)() for _ in range(3))
            canonical = (ct.c_uint32 * (n * m))()
            options = _Options()
            options.getcanon, options.defaultptn = 1, 1
            options.linelength, options.tc_level, options.maxinvarlevel = 78, 100, 1
            options.dispatch = ct.addressof(ct.c_byte.in_dll(lib, 'dispatch_graph'))
            stats = _Stats()
            lib.densenauty(data, lab, ptn, orbits, ct.byref(options), ct.byref(stats), m, n, canonical)
            if stats.errstatus:
                raise RuntimeError(f'Nauty error {stats.errstatus}')
            return list(lab), bytes(canonical), stats, list(orbits)

    def certificate(self, graph):
        return self._run(graph)[1]

    def canon_label(self, graph):
        return self._run(graph)[0]

    def autgrp(self, graph):
        _, _, stats, orbits = self._run(graph)
        return [], stats.grpsize1, stats.grpsize2, orbits, stats.numorbits


try:
    import pynauty as backend
except ImportError:
    backend = NativeNauty()

Graph = backend.Graph
certificate = backend.certificate
canon_label = backend.canon_label
autgrp = backend.autgrp
__version__ = backend.__version__


def canonical(raw):
    graph = backend.Graph(number_of_vertices=len(raw), directed=False,
        adjacency_dict={i: np.flatnonzero(row).tolist() for i, row in enumerate(raw)})
    if isinstance(backend, NativeNauty):
        order, certificate, stats, _ = backend._run(graph)
        return np.asarray(order), certificate, (stats.grpsize1 == 1 and stats.grpsize2 == 0)
    order = np.asarray(backend.canon_label(graph))
    _, size, exponent, _, _ = backend.autgrp(graph)
    return order, backend.certificate(graph), size == 1 and exponent == 0


def match(a, b):
    ia, ca, _ = canonical(a)
    ib, cb, _ = canonical(b)
    if ca != cb:
        return None, False
    p = np.empty(len(a), dtype=int)
    p[ia] = ib
    if not np.array_equal(a, b[np.ix_(p, p)]):
        raise RuntimeError('Nauty witness verification failed.')
    return p, True

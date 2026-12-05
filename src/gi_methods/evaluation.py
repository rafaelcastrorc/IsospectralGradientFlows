"""Exact certificates, planted-node accuracy and common per-pair timing."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

import numpy as np
import pandas as pd

from . import _reference as ref
from .matching import permutation_matrix
from .solvers import Result


def implementation_identity():
    import hashlib
    root = Path(__file__).resolve().parent
    identity = {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*.py'))}
    identity['canonical_main'] = ref.reference_identity()
    return identity


def metrics(case, result, *, method='solver', seed=0, parameters=0):
    p, label = result.permutation, bool(case.get('label', True))
    canonical_case = dict(case)
    canonical_case.setdefault('graph_id', case.get('graph_A', case['case_id']))
    canonical_case.setdefault('name', case['case_id'])
    row = ref.result_row(canonical_case, method, seed,
        permutation_matrix(p, case['n']), result.seconds, parameters)
    correct = row['correct']
    if result.status == 'ISO' and not correct:
        raise ValueError('Invalid ISO certificate.')
    if result.status == 'NONISO' and label:
        raise ValueError('Exact solver contradicted a positive pair.')
    if correct and not label:
        raise ValueError('Negative pair has an isomorphism certificate.')
    node = None if not label else (0. if p is None else float(np.mean(p == np.asarray(case['P']).argmax(-1))))
    # For the supported simple undirected binary graphs, each mismatched edge
    # contributes two entries to the squared Frobenius residual.
    residual = None if row['mismatched_edges'] is None else float(2 * row['mismatched_edges'])
    row.update(label=label,
        unique=bool(case.get('unique', False)), status=result.status,
        exact_gi=bool(correct) if label else None, node_acc=node, raw_squared_residual=residual,
        seconds=result.seconds, permutation=None if p is None else p.tolist(), stats=result.stats)
    return row


def summary(rows):
    data = pd.DataFrame(rows)
    if data.empty:
        return data
    # Accept older Ronghan row files while using main's metric/report functions.
    for column, value in (('seed', 0), ('parameters', 0)):
        if column not in data:
            data[column] = value
    if 'correct' not in data:
        data['correct'] = data.exact_gi.fillna(False).astype(bool)
    output = []
    for (method, seed), group in data.groupby(['method', 'seed'], sort=False):
        pos, neg = group[group.label], group[~group.label]
        rigid = pos[pos.unique]
        overall = ref.result_tables(pos)['overall'].iloc[0] if len(pos) else None
        macro = ref.validation_score(pos) if len(pos) else None
        output.append(dict(method=method, seed=int(seed), positive_pairs=len(pos),
            exact_gi=float(overall['correct'] / overall['pairs']) if len(pos) else None,
            exact_gi_count=int(overall['correct']) if len(pos) else 0, macro_exact_gi=macro,
            node_acc=float(pos.node_acc.mean()) if len(pos) else None,
            rigid_node_acc=float(rigid.node_acc.mean()) if len(rigid) else None,
            negative_pairs=len(neg), certified_negative_count=int((neg.status == 'NONISO').sum()),
            unknown_count=int((group.status == 'UNKNOWN').sum()), timeout_count=int((group.status == 'TIMEOUT').sum()),
            error_count=int((group.status == 'ERROR').sum()), mean_seconds=float(group.seconds.mean()),
            p95_seconds=float(group.seconds.quantile(.95))))
    return pd.DataFrame(output)


class IsolatedSolver:
    """Persistent worker; restart after a hard per-pair timeout."""
    def __init__(self, method, *, checkpoint=None, device='cpu', timeout=10., **settings):
        self.method, self.timeout = method, float(timeout)
        self.config = dict(method=method, checkpoint=str(checkpoint) if checkpoint else None, device=device, **settings)
        self.process = None

    def _read(self):
        process, messages = self.process, self.messages
        for line in process.stdout:
            if line.startswith('GIRESULT\t'):
                messages.put(json.loads(line.split('\t', 1)[1]))
        messages.put({'error': 'Worker terminated.'})

    def _start(self):
        self.messages = queue.Queue()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in sys.path if p))
        env['GI_REFERENCE_NOTEBOOK'] = str(ref.reference_source_path())
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[key] = '1'
        self.process = subprocess.Popen([sys.executable, '-m', 'gi_methods.worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, env=env)
        try:
            threading.Thread(target=self._read, daemon=True).start()
            self.process.stdin.write(json.dumps(self.config) + '\n')
            self.process.stdin.flush()
            message = self.messages.get(timeout=60.)
            if not message.get('ready'):
                raise RuntimeError(message.get('error', 'Worker failed to start.'))
        except BaseException:
            self.close()
            raise

    def solve(self, A_raw, B_raw, T0=None):
        if self.process is None:
            self._start()
        self.process.stdin.write(json.dumps(dict(A=np.asarray(A_raw).tolist(), B=np.asarray(B_raw).tolist(),
            T0=None if T0 is None else np.asarray(T0).tolist())) + '\n')
        self.process.stdin.flush()
        try:
            started = self.messages.get(timeout=60.)
            if not started.get('started'):
                raise RuntimeError(started.get('error', 'Worker input failed.'))
            message = self.messages.get(timeout=self.timeout)
        except queue.Empty:
            self.close()
            return Result(None, 'TIMEOUT', self.timeout, {'budget_seconds': self.timeout})
        if message.get('seconds', 0.) > self.timeout:
            self.close()
            return Result(None, 'TIMEOUT', self.timeout, {'budget_seconds': self.timeout})
        if 'error' in message:
            return Result(None, 'ERROR', message.get('seconds', 0.), {'error': message['error']})
        return Result(None if message['permutation'] is None else np.asarray(message['permutation'], dtype=int),
            message['status'], message['seconds'], message['stats'])

    def close(self):
        if self.process is not None:
            process = self.process
            try:
                process.kill()
                process.wait(timeout=5.)
            finally:
                self.process = None
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                finally:
                    process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def evaluate(solvers, cases, *, output=None):
    rows = []
    handle = None
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError('Choose a new result path; existing results are immutable.')
        handle = path.open('w', encoding='utf-8')
    try:
        for method, solver in solvers.items():
            for case in cases:
                row = metrics(case, solver.solve(case['A_raw'], case['B_raw'], case['T0']), method=method)
                rows.append(row)
                if handle:
                    handle.write(json.dumps(row) + '\n')
                    handle.flush()
    finally:
        if handle:
            handle.close()
    return rows, summary(rows)

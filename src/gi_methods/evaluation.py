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

from .matching import verify
from .solvers import Result


def implementation_identity():
    import hashlib
    root = Path(__file__).resolve().parent
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*.py'))}


def metrics(case, result):
    p, label = result.permutation, bool(case.get('label', True))
    correct = verify(case['A_raw'], case['B_raw'], p)
    if result.status == 'ISO' and not correct:
        raise ValueError('Invalid ISO certificate.')
    if result.status == 'NONISO' and label:
        raise ValueError('Exact solver contradicted a positive pair.')
    if correct and not label:
        raise ValueError('Negative pair has an isomorphism certificate.')
    node = None if not label else (0. if p is None else float(np.mean(p == np.asarray(case['P']).argmax(-1))))
    residual = None if p is None else float(np.square(case['A_raw'] - case['B_raw'][np.ix_(p, p)]).sum())
    return dict(case_id=case['case_id'], family=case['family'], n=case['n'], label=label,
        unique=bool(case.get('unique', False)), status=result.status,
        exact_gi=bool(correct) if label else None, node_acc=node, raw_squared_residual=residual,
        seconds=result.seconds, permutation=None if p is None else p.tolist(), stats=result.stats)


def summary(rows):
    data = pd.DataFrame(rows)
    if data.empty:
        return data
    output = []
    for method, group in data.groupby('method', sort=False):
        pos, neg = group[group.label], group[~group.label]
        rigid = pos[pos.unique]
        exact = pd.to_numeric(pos.exact_gi)
        macro = pos.assign(exact_gi=exact).groupby(['family', 'n']).exact_gi.mean().mean()
        output.append(dict(method=method, positive_pairs=len(pos), exact_gi=float(exact.mean()) if len(pos) else None,
            exact_gi_count=int(exact.sum()), macro_exact_gi=float(macro) if len(pos) else None,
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
            # Startup can time out or fail before the normal solve cleanup runs.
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
                    # Closing stdin can flush bytes after the worker has exited.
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
                row = dict(method=method, **metrics(case, solver.solve(case['A_raw'], case['B_raw'], case['T0'])))
                rows.append(row)
                if handle:
                    handle.write(json.dumps(row) + '\n')
                    handle.flush()
    finally:
        if handle:
            handle.close()
    return rows, summary(rows)

"""Exercise every backend on fresh sanity pairs, outside the held-out datasets."""
import hashlib
import json
import networkx as nx
import numpy as np
from _bootstrap import ROOT, extended
from gi_methods import _reference as ref
from gi_methods.evaluation import IsolatedSolver, evaluate
from gi_methods.solvers import METHODS
from gi_methods.opc import finite_chain


def main():
    rng = np.random.default_rng(20261203)
    graphs = [nx.to_numpy_array(nx.cycle_graph(12)),
        nx.to_numpy_array(nx.gnp_random_graph(13, .4, seed=51)), finite_chain('*CC*', 5)[0]]
    cases = []
    for i, a in enumerate(graphs):
        q = rng.permutation(len(a))
        cases.append(dict(case_id=f'sanity-pos-{i}', family='sanity', n=len(a), label=True,
            A_raw=a, B_raw=a[np.ix_(q, q)], P=np.eye(len(a))[np.argsort(q)],
            T0=ref.haar_orthogonal(len(a), rng), unique=i == 1))
    a = nx.to_numpy_array(nx.complete_bipartite_graph(3, 3))
    b = nx.to_numpy_array(nx.circular_ladder_graph(3))
    cases.append(dict(case_id='sanity-neg', family='sanity', n=6, label=False,
        A_raw=a, B_raw=b, P=None, T0=ref.haar_orthogonal(6, rng), unique=False))
    weights = extended(ROOT / 'weights/common20k')
    manifest = json.loads((weights / 'manifest.json').read_text())['models']
    rows = []
    for method in METHODS:
        record = manifest.get(method.removesuffix('_deep32'))
        checkpoint = weights / record['file'] if record else None
        if record:
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == record['sha256']
        with IsolatedSolver(method, checkpoint=checkpoint, timeout=10.) as solver:
            results, table = evaluate({method: solver}, cases)
        rows.extend(results)
        if any(r['status'] in ('ERROR', 'TIMEOUT') for r in results):
            raise RuntimeError(f'{method} failed: {results}')
        if method in ('nauty', 'bliss'):
            assert all(r['status'] == ('ISO' if r['label'] else 'NONISO') for r in results)
        print(method, table[['exact_gi_count', 'certified_negative_count', 'error_count']].to_dict('records'), flush=True)
    folder = extended(ROOT / 'integration_checks')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'backend_sanity.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()

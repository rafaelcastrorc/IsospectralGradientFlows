"""Isolated solver process for bounded comparisons."""
import json
import sys
import time
import numpy as np
import torch
from .solvers import Solver, load_model


def send(value):
    print('GIRESULT\t' + json.dumps(value), flush=True)


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(False)
    try:
        config = json.loads(sys.stdin.readline())
        checkpoint = config.pop('checkpoint')
        method = config['method']
        model = load_model(method.removesuffix('_deep32'), checkpoint, config['device']) if checkpoint else None
        solver = Solver(**config, model=model)
        send({'ready': True})
    except Exception as error:
        send({'error': f'{type(error).__name__}: {error}'})
        return
    for line in sys.stdin:
        start = time.perf_counter()
        try:
            message = json.loads(line)
            a, b, t = (None if message[k] is None else np.asarray(message[k], dtype=np.float32) for k in ('A', 'B', 'T0'))
            send({'started': True})
            start = time.perf_counter()
            result = solver.solve(a, b, t)
            send(dict(permutation=None if result.permutation is None else result.permutation.tolist(),
                status=result.status, seconds=result.seconds, stats=result.stats))
        except Exception as error:
            send({'error': f'{type(error).__name__}: {error}', 'seconds': time.perf_counter() - start})


if __name__ == '__main__':
    main()

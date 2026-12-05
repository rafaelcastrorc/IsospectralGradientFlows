"""Stress test the frozen learned flow on CPU or CUDA and the nauty matcher on CPU.

Run from the workspace root. The runner prints per-pair results to the terminal.
Use --timeout 180 to change the nauty deadline and --output to save a CSV.
"""
import argparse
import ast
from collections import Counter
from contextlib import nullcontext
import csv
import faulthandler
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import signal
import time

# Set before importing numerical libraries, including in spawned workers.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
NOTEBOOK = PROJECT / "Learned_Isospectral_Flows_Research_Template.ipynb"
EXPERIMENT = "35363363223f0cd31fec248f"
WEIGHTS = PROJECT / "gi_experiments/datasets/9624d142d7f6d6f3f1ba5aff/learned_flow" / EXPERIMENT / "best.pt"


def notebook_definitions(names, namespace):
    """Load the named original definitions without running training or archived reports."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    needed = set(names.split())
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if not any(f"def {name}(" in source or f"class {name}(" in source for name in needed):
            continue
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in needed]
        exec(compile(tree, str(NOTEBOOK), "exec"), namespace)
        needed.difference_update(node.name for node in tree.body)
    if needed:
        raise ValueError(f"Missing notebook definitions: {needed}")
    return namespace


def nauty_worker(A, B, budget, channel, trace=False, match=None):
    import pynauty

    ns = notebook_definitions("validate_adjacency _nauty_graph verify_permutation nauty_match",
                              dict(np=np, nx=nx, pynauty=pynauty))
    # The OS terminates the worker even when a canonical-label call is inside C.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    if trace:
        faulthandler.dump_traceback_later(budget / 2)
    started = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        permutation = ns["nauty_match"](A, B) if match is None else match(A, B, ns)
        elapsed = time.perf_counter() - started
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if trace:
            faulthandler.cancel_dump_traceback_later()
    channel.send(("verified" if permutation is not None else "no_verified_match", elapsed))
    channel.close()


def nauty_result(case, budget, trace, *, match=None):
    ctx = mp.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=nauty_worker,
                         args=(case["A_raw"], case["B_raw"], budget, send, trace, match))
    worker.start()
    send.close()
    worker.join()
    try:
        if worker.exitcode == -signal.SIGALRM:
            return "timeout", budget
        if worker.exitcode:
            return f"worker_error_{worker.exitcode}", None
        return receive.recv()
    finally:
        receive.close()
        worker.close()


def rook_shrikhande_components():
    """Build two nonisomorphic strongly regular graphs with parameters (16,6,2,2)."""
    rook, shrikhande = nx.Graph(), nx.Graph()
    for i in range(4):
        for j in range(4):
            for d in (1, 2, 3):
                rook.add_edge((i, j), ((i+d) % 4, j))
                rook.add_edge((i, j), (i, (j+d) % 4))
            for a, b in ((1, 0), (0, 1), (1, 1)):
                shrikhande.add_edge((i, j), ((i+a) % 4, (j+b) % 4))
    return rook, shrikhande


def union_graph(n):
    return nx.disjoint_union_all(rook_shrikhande_components() * (n // 32))


def graphs(*, extended=False):
    for n in (32, 64, 96, 128):
        yield "rook_shrikhande", union_graph(n)
    for raw in (HERE / "miyazaki.s6").read_bytes().splitlines():
        yield "mz_aug2", nx.from_sparse6_bytes(raw)
    for n in (32, 128, 384):
        yield "erdos_renyi", nx.gnp_random_graph(n, 0.4, seed=9000+n)
    yield "random_6_regular", nx.random_regular_graph(6, 128, seed=9128)
    if extended:
        rook, shrikhande = rook_shrikhande_components()
        yield "rook_only", nx.disjoint_union_all([rook] * 8)
        yield "shrikhande_only", nx.disjoint_union_all([shrikhande] * 8)
        cone = union_graph(128)
        apex = len(cone)
        cone.add_edges_from((apex, vertex) for vertex in range(apex))
        yield "rook_shrikhande_cone", cone
        yield "mz_aug2", nx.from_sparse6_bytes((HERE / "miyazaki_576.s6").read_bytes().strip())
        yield "random_cubic", nx.random_regular_graph(3, 576, seed=9128)


def select_flow_device(torch, requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested)
    except RuntimeError:
        raise ValueError("--device must be cpu, cuda, cuda:N, or auto.") from None
    if device == torch.device("cpu"):
        return device
    if device.type != "cuda":
        raise ValueError("--device must be cpu, cuda, cuda:N, or auto.")
    if not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but PyTorch has no access to a CUDA GPU. "
                         "Use a GPU runtime or pass --device cpu.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is outside the visible GPU range.")
    return torch.device("cuda", index)


def display_time(seconds, *, timed_out=False):
    if seconds is None:
        return "-"
    if timed_out:
        return f">={seconds:g} s"
    if seconds < 1:
        return f"{seconds * 1000:.3f} ms"
    return f"{seconds:.3f} s"


def parse_vertex_count(value):
    if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", value):
        raise argparse.ArgumentTypeError("Use a vertex count such as 36692 or 36,692.")
    return int(value.replace(",", ""))


def main(args):
    import math
    import operator
    from collections import defaultdict
    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from scipy.optimize import linear_sum_assignment

    torch.set_num_threads(4)
    try:
        device = torch.device("cpu") if args.nauty_only else select_flow_device(torch, args.device)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    gpu_name = None
    if device.type == "cuda":
        # Match the notebook's default float32 precision for matrix products and convolutions.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu_name = torch.cuda.get_device_name(device)
    print(f"Nauty runs on CPU with a {args.budget:g}-second timeout per pair.", flush=True)
    ns = notebook_definitions(
        "validate_adjacency normalize_adjacency haar_orthogonal make_case verify_permutation "
        "_positive_integer _batch_inputs LearnedFlowNetwork cayley_step ReferenceLearnedFlow "
        "load_checkpoint sha256_file synchronize output_scores _forward_with_path model_dtype "
        "result_row adjacency_mismatches round_scores evaluate_model",
        dict(locals(), np=np, nx=nx, hashlib=hashlib, Path=Path, time=time, DEVICE=device))
    if not args.nauty_only:
        print(f"Learned-flow device: {device}" + (f" ({gpu_name})" if gpu_name else ""), flush=True)
        model, metadata = ns["load_checkpoint"](ns["ReferenceLearnedFlow"](), WEIGHTS,
                                                expected_id=EXPERIMENT, expected_step=16000, freeze=True)
        print("Frozen checkpoint SHA-256", metadata["sha256"], flush=True)
    fields = ["family", "n", "edges", "seed", "pair_sha256", "budget_s", "nauty_status",
              "nauty_seconds_or_limit", "flow_status", "flow_seconds", "flow_edge_mismatches",
              "nauty_device", "flow_device", "flow_gpu", "flow_warmup"]
    selected = [(f, g) for f, g in graphs(extended=args.extended) if (args.family is None or args.family == f)
                and (args.size is None or len(g) == args.size)]
    if not selected:
        raise ValueError("No graph matches the family and size filters")
    nauty_columns = "{:<19} {:>8} {:>8}  {:<17} {:>14}"
    flow_columns = "  {:<17} {:>14}"
    nauty_counts = Counter()
    flow_verified = 0
    warmed_sizes = set()
    with (args.output.open("x", newline="") if args.output is not None else nullcontext()) as f:
        writer = csv.DictWriter(f, fieldnames=fields) if f is not None else None
        if writer is not None:
            writer.writeheader()
            f.flush()
        header = nauty_columns.format("Graph family", "Vertices", "Seed", "Nauty status", "Nauty time")
        if not args.nauty_only:
            header += flow_columns.format("Flow status", "Flow time")
        print(header, flush=True)
        for family, graph in selected:
            raw = ns["validate_adjacency"](graph)
            # The standard training-record builder calls nauty for IDs and uniqueness.
            # Inference does not consume uniqueness. Avoid solving the test instance in setup.
            record = dict(n=len(raw), raw=raw, adj=ns["normalize_adjacency"](raw),
                          graph_id=hashlib.sha256(raw.tobytes()).hexdigest(),
                          unique=None, name=f"{family}-{len(raw)}", family=family)
            for seed in args.seed or (7301, 7302):
                case = ns["make_case"](record, np.random.default_rng(seed), f"{record['name']}-{seed}")
                assert ns["verify_permutation"](case["A_raw"], case["B_raw"], case["P"])
                digest = hashlib.sha256(case["A_raw"].tobytes() + case["B_raw"].tobytes()).hexdigest()
                status, elapsed = nauty_result(case, args.budget, args.trace)
                nauty_counts[status] += 1
                elapsed_text = display_time(elapsed, timed_out=status == "timeout")
                line = nauty_columns.format(family, len(raw), seed, status, elapsed_text)
                row = dict(family=family, n=len(raw), edges=graph.number_of_edges(), seed=seed,
                           pair_sha256=digest, budget_s=args.budget, nauty_status=status,
                           nauty_seconds_or_limit=elapsed, nauty_device="cpu")
                if not args.nauty_only:
                    if args.warmup and len(raw) not in warmed_sizes:
                        ns["evaluate_model"](model, [case], device, batch_size=1)
                        warmed_sizes.add(len(raw))
                    out = ns["evaluate_model"](model, [case], device, batch_size=1).iloc[0]
                    flow_status = "verified" if out.correct else "no_verified_match"
                    flow_verified += int(out.correct)
                    line += flow_columns.format(flow_status, display_time(out.seconds))
                    row.update(flow_status=flow_status,
                               flow_seconds=out.seconds, flow_edge_mismatches=out.mismatched_edges,
                               flow_device=str(device), flow_gpu=gpu_name, flow_warmup=args.warmup)
                if writer is not None:
                    writer.writerow(row)
                    f.flush()
                print(line, flush=True)
    total = nauty_counts.total()
    print(f"Nauty verified {nauty_counts['verified']}/{total} pairs "
          f"and timed out on {nauty_counts['timeout']}.", flush=True)
    if not args.nauty_only:
        print(f"Learned flow verified {flow_verified}/{total} pairs on {device}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "enron"), default="synthetic",
                        help="Benchmark suite (default: synthetic)")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--size", type=parse_vertex_count, metavar="N",
                       help="Run only one vertex count, e.g. 36692 or 36,692")
    sizes.add_argument("--dataset-sizes", nargs="+", metavar="N",
                       help="Enron sizes, including 'full' (default: 1005 5000 10000 full)")
    parser.add_argument("--enron-path", type=Path, help="Override the bundled SNAP Enron edge list")
    parser.add_argument("--sparse-nauty", type=Path, help="Path to the compiled sparse nauty helper")
    parser.add_argument("--output", type=Path, help="Optional path to a new CSV file")
    parser.add_argument("--timeout", "--budget", dest="budget", type=float, default=10,
                        help="Nauty wall-clock limit per graph pair in seconds (default: 10)")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--family")
    parser.add_argument("--extended", action="store_true",
                        help="Include the connected timeout examples and their additional control")
    parser.add_argument("--device", default="cpu",
                        help="Learned-flow device: cpu (default), cuda, cuda:N, or auto")
    parser.add_argument("--warmup", action="store_true",
                        help="Run one untimed learned-flow pass at each graph size")
    parser.add_argument("--nauty-only", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Log a solver stack snapshot halfway to its deadline")
    args = parser.parse_args()
    if not 0 < args.budget < float("inf"):
        parser.error("--timeout must be positive and finite")
    if args.dataset == "enron":
        if args.family or args.extended or args.trace or args.warmup or args.device != "cpu":
            parser.error("Enron mode uses --size or --dataset-sizes and a CPU-only sparse nauty matcher.")
        from enron_benchmark import run_enron

        try:
            raise SystemExit(run_enron(args))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        if args.dataset_sizes or args.enron_path or args.sparse_nauty:
            parser.error("Dataset sizes, Enron path, and sparse helper require --dataset enron.")
        main(args)

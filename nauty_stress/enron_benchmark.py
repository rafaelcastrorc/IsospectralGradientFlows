"""Benchmark sparse nauty on nested induced subgraphs of the SNAP Enron network."""

from collections import Counter
from contextlib import nullcontext
import csv
import hashlib
from itertools import chain, islice
from pathlib import Path
import subprocess
import sys
import time

import networkx as nx
import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "data" / "email-Enron.txt.gz"
DEFAULT_SIZES = ("1005", "5000", "10000", "full")
FIELDS = (
    "dataset", "n", "edges", "seed", "pair_sha256", "budget_s", "nauty_status",
    "nauty_seconds_or_limit", "input_seconds", "label_a_seconds", "label_b_seconds",
    "verify_seconds", "nodes_a", "nodes_b", "peak_rss_a_kib", "peak_rss_b_kib",
    "nauty_device", "backend", "error",
)


def select_sizes(tokens, full_size):
    sizes = []
    for token in tokens:
        try:
            size = full_size if token == "full" else int(token)
        except ValueError:
            raise ValueError(f"Invalid Enron size {token!r}. Use an integer or 'full'.") from None
        if not 2 <= size <= full_size:
            raise ValueError(f"Enron size must be 2 through {full_size}, or 'full'.")
        if size not in sizes:
            sizes.append(size)
    return sizes


def enron_subgraphs(graph, tokens):
    sizes = select_sizes(tokens, len(graph))
    largest_request = max((n for n in sizes if n != len(graph)), default=0)
    components = sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(c)))
    roots = map(min, components)
    bfs = chain.from_iterable(
        chain((root,), (end for _, end in nx.bfs_edges(graph, root, sort_neighbors=sorted)))
        for root in roots
    )
    prefix = list(islice(bfs, largest_request))
    for n in sizes:
        yield graph if n == len(graph) else graph.subgraph(prefix[:n])


def csr_input(adjacency):
    rows = [f"{len(adjacency)} {sum(map(len, adjacency))}"]
    rows.extend(" ".join(map(str, (len(row), *row))) for row in adjacency)
    return "\n".join(rows) + "\n"


def canonical_order(binary, graph_input, deadline, row, suffix):
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(str(binary), 0)
    output = subprocess.run([str(binary)], input=graph_input, capture_output=True,
                            text=True, timeout=remaining, check=True).stdout
    header, labels = output.splitlines()
    seconds, nodes, peak_rss = header.split()
    row[f"label_{suffix}_seconds"] = float(seconds)
    row[f"nodes_{suffix}"] = int(nodes)
    row[f"peak_rss_{suffix}_kib"] = int(peak_rss) if int(peak_rss) >= 0 else None
    return list(map(int, labels.split()))


def verify_match(A, B, order_a, order_b):
    vertices = list(range(len(A)))
    if sorted(order_a) != vertices or sorted(order_b) != vertices:
        raise ValueError("The sparse nauty helper returned an invalid vertex order.")
    mapping = dict(zip(order_a, order_b, strict=True))
    return all({mapping[v] for v in row} == set(B[mapping[u]]) for u, row in enumerate(A))


def measure_pair(binary, B, seed, budget, edge_count):
    setup_start = time.perf_counter()
    relabel = np.random.default_rng(seed).permutation(len(B)).tolist()
    A = [[] for _ in B]
    for u, neighbors in enumerate(B):
        A[relabel[u]] = sorted(relabel[v] for v in neighbors)
    input_a, input_b = csr_input(A), csr_input(B)
    digest = hashlib.sha256((input_a + input_b).encode("ascii")).hexdigest()
    row = dict(dataset="enron", n=len(B), edges=edge_count, seed=seed, pair_sha256=digest,
               budget_s=budget, input_seconds=time.perf_counter() - setup_start,
               nauty_device="cpu", backend="sparsenauty")
    start = time.perf_counter()
    deadline = start + budget
    try:
        order_a = canonical_order(binary, input_a, deadline, row, "a")
        order_b = canonical_order(binary, input_b, deadline, row, "b")
        verify_start = time.perf_counter()
        verified = verify_match(A, B, order_a, order_b)
        row["verify_seconds"] = time.perf_counter() - verify_start
        elapsed = time.perf_counter() - start
        if elapsed >= budget:
            status, elapsed = "timeout", budget
        else:
            status = "verified" if verified else "no_verified_match"
    except subprocess.TimeoutExpired:
        status, elapsed = "timeout", budget
    except (subprocess.CalledProcessError, ValueError) as exc:
        status, elapsed = "backend_error", time.perf_counter() - start
        row["error"] = (getattr(exc, "stderr", None) or str(exc)).strip()
    row.update(nauty_status=status, nauty_seconds_or_limit=elapsed)
    return row


def run_enron(args):
    path = args.enron_path or DATA_PATH
    if not path.is_file():
        raise ValueError(f"SNAP Enron edge list is missing at {path}. Supply it with --enron-path.")
    binary = args.sparse_nauty or Path(sys.executable).with_name("nauty_sparse_label")
    if not binary.is_file():
        raise ValueError(f"Sparse nauty helper is missing at {binary}. See the Enron build instructions.")
    binary = binary.resolve()
    graph = nx.read_edgelist(path, nodetype=int, data=False, create_using=nx.Graph)
    if len(graph) < 2 or nx.number_of_selfloops(graph):
        raise ValueError("The Enron edge list must describe a loopless graph with at least two vertices.")
    sizes = (args.size,) if args.size is not None else args.dataset_sizes or DEFAULT_SIZES
    cases = list(enron_subgraphs(graph, sizes))
    print(f"SNAP Enron: {len(graph):,} vertices, {graph.number_of_edges():,} undirected edges. "
          f"Sparse nauty CPU deadline: {args.budget:g} s per pair.", flush=True)
    columns = "{:>8} {:>9} {:>6}  {:<18} {:>12}"
    print(columns.format("Vertices", "Edges", "Seed", "Nauty status", "Pair time"), flush=True)
    counts = Counter()
    with (args.output.open("x", newline="") if args.output is not None else nullcontext()) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS) if handle is not None else None
        if writer is not None:
            writer.writeheader()
        for case in cases:
            vertices = sorted(case)
            index = {v: label for label, v in enumerate(vertices)}
            adjacency = [sorted(index[w] for w in case[v]) for v in vertices]
            for seed in args.seed or (7301, 7302):
                row = measure_pair(binary, adjacency, seed, args.budget, case.number_of_edges())
                status = row["nauty_status"]
                counts[status] += 1
                if writer is not None:
                    writer.writerow(row)
                    handle.flush()
                limit = ">=" if status == "timeout" else ""
                elapsed = f"{limit}{row['nauty_seconds_or_limit']:.3f} s"
                print(columns.format(row["n"], row["edges"], seed, status, elapsed), flush=True)
                if row.get("error"):
                    print(row["error"], file=sys.stderr, flush=True)
    print(f"Nauty verified {counts['verified']}/{counts.total()} pairs and timed out on "
          f"{counts['timeout']}.", flush=True)
    return 1 if counts["backend_error"] or counts["no_verified_match"] else 0

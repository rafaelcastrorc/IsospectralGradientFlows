"""Measure dense nauty search for every rook–Shrikhande mix at selected sizes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import hashlib
from pathlib import Path
import subprocess

from run import np, nx, rook_shrikhande_components


def measure_label(probe, adjacency, node_limit):
    edges = np.transpose(np.nonzero(np.triu(adjacency, k=1)))
    lines = [f"{len(adjacency)} {len(edges)} {node_limit}"]
    lines.extend(f"{u} {v}" for u, v in edges)
    output = subprocess.run([probe], input="\n".join(lines) + "\n", text=True,
                            capture_output=True, check=True).stdout.splitlines()
    status, nodes, seconds = output[0].split()
    row = dict(status=status, visit_count=int(nodes), cpu_seconds=float(seconds))
    if status == "node_limit":
        if row["visit_count"] < node_limit:
            raise ValueError("The probe stopped before reaching the requested node limit.")
        return row, None
    if status != "completed":
        raise ValueError(f"Unexpected probe status {status!r}.")
    order = np.fromstring(output[1], dtype=int, sep=" ")
    if not np.array_equal(np.sort(order), np.arange(len(adjacency))):
        raise ValueError("The probe returned an invalid canonical vertex order.")
    return row, adjacency[np.ix_(order, order)]


def measure_mix(mix, *, probe, node_limit, seeds, components):
    rook_count, shrikhande_count = mix
    rook, shrikhande = components
    pairs = min(mix)
    # Preserve the existing benchmark's labeling for balanced mixtures.
    graph = nx.disjoint_union_all([rook, shrikhande] * pairs + [rook] * (rook_count - pairs)
                                  + [shrikhande] * (shrikhande_count - pairs))
    base = nx.to_numpy_array(graph, dtype=np.uint8)
    reference = None
    measurements = []
    for seed in (None, *seeds):
        adjacency = base
        if seed is not None:
            order = np.random.default_rng(seed).permutation(len(base))
            adjacency = base[np.ix_(order, order)]
        stats, canonical = measure_label(probe, adjacency, node_limit)
        if canonical is not None:
            if reference is not None and not np.array_equal(reference, canonical):
                raise ValueError(f"Completed canonical forms disagree for mixture {mix}.")
            reference = canonical
        measurements.append(dict(vertices=len(base), edges=graph.number_of_edges(),
                                 rook_components=rook_count, shrikhande_components=shrikhande_count,
                                 labeling="original" if seed is None else "random",
                                 seed=seed, graph_sha256=hashlib.sha256(adjacency.tobytes()).hexdigest(),
                                 node_limit=node_limit, **stats))
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True, help="Compiled nauty_dense_probe executable")
    parser.add_argument("--output", type=Path, required=True, help="Path to a new CSV")
    parser.add_argument("--components", type=int, nargs="+", default=list(range(8, 0, -1)),
                        help="Total component counts to test (default: 8 down to 1)")
    parser.add_argument("--seed", type=int, action="append", help="Relabeling seed (repeatable)")
    parser.add_argument("--node-limit", type=int, default=1_000_000, help="Limit per canonical label")
    parser.add_argument("--jobs", type=int, default=1, help="Number of mixtures to measure concurrently")
    args = parser.parse_args()
    seeds = tuple(dict.fromkeys(args.seed if args.seed is not None else range(7301, 7306)))
    if min(args.components) < 1 or args.node_limit < 1 or args.jobs < 1 or min(seeds) < 0:
        parser.error("Component counts, node limit, and job count must be positive, and seeds nonnegative.")
    mixes = [(total - shrikhande, shrikhande) for total in dict.fromkeys(args.components)
             for shrikhande in range(total + 1)]
    measure = partial(measure_mix, probe=args.probe.resolve(), node_limit=args.node_limit,
                      seeds=seeds, components=rook_shrikhande_components())
    fields = ("vertices", "edges", "rook_components", "shrikhande_components", "labeling", "seed",
              "graph_sha256", "node_limit", "status", "visit_count", "cpu_seconds")
    with args.output.open("x", newline="") as output, ThreadPoolExecutor(max_workers=args.jobs) as pool:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        print("Vertices  Rook  Shrikhande  Limits / labelings  Min. nodes  Max. nodes", flush=True)
        for (rook, shrikhande), rows in zip(mixes, pool.map(measure, mixes), strict=True):
            writer.writerows(rows)
            output.flush()
            limits = sum(row["status"] == "node_limit" for row in rows)
            nodes = [row["visit_count"] for row in rows]
            max_text = f"{'≥' if limits else ''}{max(nodes):,}"
            print(f"{rows[0]['vertices']:8} {rook:5} {shrikhande:11} {limits:11}/{len(rows):<8} "
                  f"{min(nodes):11,} {max_text:>11}", flush=True)


if __name__ == "__main__":
    main()

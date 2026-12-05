"""Reproduce the 128-vertex whole-graph nauty timeout and test component matching."""

import argparse
from collections import defaultdict
from functools import partial
import hashlib
import math
import time

from run import HERE, display_time, nauty_result, notebook_definitions, np, nx
import pynauty

FIXTURE = HERE / "rook_shrikhande_128_7301.npz"
PAIR_SHA256 = "396a12f66335f09b8beefabe2a0ff6ae88390f70bebca4ee00adb579f4735ffa"


def load_pair(validate_adjacency):
    with np.load(FIXTURE, allow_pickle=False) as data:
        A = validate_adjacency(data["A"])
        B = validate_adjacency(data["B"])
        planted = data["order"]
    digest = hashlib.sha256(A.tobytes() + B.tobytes()).hexdigest()
    if A.shape != (128, 128) or digest != PAIR_SHA256:
        raise ValueError("The fixture does not match the archived 128-vertex pair.")
    if not np.array_equal(np.sort(planted), np.arange(len(A))):
        raise ValueError("The planted order must be a vertex permutation.")
    if not np.array_equal(A, B[np.ix_(planted, planted)]):
        raise ValueError("The planted permutation does not preserve the graph.")
    return A, B


def canonical_components(adjacency, to_nauty_graph):
    """Group components by the adjacency matrix in their canonical order."""
    groups = defaultdict(list)
    graph = nx.from_numpy_array(adjacency)
    for component in nx.connected_components(graph):
        vertices = np.array(sorted(component))
        local = adjacency[np.ix_(vertices, vertices)]
        order = vertices[pynauty.canon_label(to_nauty_graph(local))]
        label = adjacency[np.ix_(order, order)].astype(np.uint8).tobytes()
        groups[label].append(order)
    return groups


def component_match(A, B, to_nauty_graph):
    groups_a = canonical_components(A, to_nauty_graph)
    groups_b = canonical_components(B, to_nauty_graph)
    counts_a = {key: len(orders) for key, orders in groups_a.items()}
    counts_b = {key: len(orders) for key, orders in groups_b.items()}
    if counts_a != counts_b:
        return None
    permutation = np.zeros_like(A)
    for key, orders_a in groups_a.items():
        for order_a, order_b in zip(orders_a, groups_b[key], strict=True):
            permutation[order_a, order_b] = 1
    return permutation


def type_colored_order(adjacency, to_nauty_graph, *, rook_first):
    """Color each vertex by its component's isomorphism-invariant 4-clique count."""
    graph = nx.from_numpy_array(adjacency)
    classes = {0: set(), 8: set()}
    component_counts = {0: 0, 8: 0}
    for component in nx.connected_components(graph):
        cliques = sum(len(clique) == 4 for clique in
                      nx.enumerate_all_cliques(graph.subgraph(component)))
        if len(component) != 16 or cliques not in classes:
            raise ValueError("The fixture contains an unexpected component.")
        classes[cliques].update(component)
        component_counts[cliques] += 1
    if component_counts != {0: 4, 8: 4} or not np.all(adjacency.sum(axis=1) == 6):
        raise ValueError("Expected four rook and four Shrikhande components of degree six.")
    colored = to_nauty_graph(adjacency)
    clique_counts = (8, 0) if rook_first else (0, 8)
    colored.set_vertex_coloring([classes[count] for count in clique_counts])
    return pynauty.canon_label(colored)


def type_colored_match(A, B, notebook, *, rook_first):
    order_a = type_colored_order(A, notebook["_nauty_graph"], rook_first=rook_first)
    order_b = type_colored_order(B, notebook["_nauty_graph"], rook_first=rook_first)
    permutation = np.zeros_like(A)
    permutation[order_a, order_b] = 1
    return permutation if notebook["verify_permutation"](A, B, permutation) else None


def main(args):
    notebook = notebook_definitions(
        "validate_adjacency _nauty_graph verify_permutation", dict(np=np, nx=nx, pynauty=pynauty)
    )
    A, B = load_pair(notebook["validate_adjacency"])
    print(f"Verified fixture {FIXTURE.name}, 128 vertices and {np.count_nonzero(A) // 2} edges.", flush=True)
    print(f"Pair SHA-256 {PAIR_SHA256}", flush=True)
    print(f"pynauty {pynauty.__version__}", flush=True)

    start = time.perf_counter()
    permutation = component_match(A, B, notebook["_nauty_graph"])
    if not notebook["verify_permutation"](A, B, permutation):
        raise SystemExit("Component-wise matching failed exact verification.")
    print(f"Component-wise matching: verified in {display_time(time.perf_counter() - start)}.", flush=True)

    case = {"A_raw": A, "B_raw": B}
    for label, match in (
        ("Rook-first coloring", partial(type_colored_match, rook_first=True)),
        ("Shrikhande-first coloring", partial(type_colored_match, rook_first=False)),
        ("Whole graph, uncolored", None),
    ):
        status, seconds = nauty_result(case, args.timeout, args.trace, match=match)
        elapsed = display_time(seconds, timed_out=status == "timeout")
        print(f"{label}: {status} ({elapsed}).", flush=True)
        if status not in {"verified", "timeout"}:
            raise SystemExit(f"{label} failed without reaching the deadline.")
        if match is None and args.expect_timeout and status != "timeout":
            raise SystemExit("The uncolored matcher finished within the specified deadline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=10, help="Deadline per whole-graph call in seconds")
    parser.add_argument("--trace", action="store_true", help="Report the stack halfway to the deadline")
    parser.add_argument("--expect-timeout", action="store_true", help="Require the deadline to be reached")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    main(args)

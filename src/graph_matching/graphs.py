"""Graph validation, canonical identities, graph families, and split construction.

Training, validation, and test graphs are pairwise non-isomorphic: nauty's
canonical certificates reject duplicates even when vertex labels differ.

A graph whose only automorphism is the identity is asymmetric. Records store this
as `unique`, because a pair built from such a graph has exactly one correct
correspondence; the split manifest counts the same graphs as `asymmetric`.
"""
from collections import defaultdict
import hashlib
import math
import warnings

import networkx as nx
import numpy as np
import pynauty


def validate_adjacency(graph, *, require_edge=True):
    """Convert a simple undirected graph or binary adjacency array to float32."""
    raw = nx.to_numpy_array(graph) if isinstance(graph, nx.Graph) else np.asarray(graph)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or len(raw) < 2:
        raise ValueError("Expected a square adjacency matrix with at least two vertices.")
    if not np.isfinite(raw).all() or not np.isin(raw, [0, 1]).all():
        raise ValueError("Adjacency entries must be finite zeros or ones.")
    if not np.array_equal(raw, raw.T) or np.any(np.diag(raw)):
        raise ValueError("Graphs must be undirected and have no self-loops.")
    if require_edge and not np.any(raw):
        raise ValueError("Spectral normalization requires at least one edge.")
    return raw.astype(np.float32, copy=True)


def _nauty_graph(raw):
    return pynauty.Graph(
        number_of_vertices=len(raw), directed=False,
        adjacency_dict={i: np.flatnonzero(raw[i]).tolist() for i in range(len(raw))},
    )


def _canonical_key(raw):
    return len(raw), pynauty.certificate(_nauty_graph(raw))


def canonical_graph_id(graph):
    raw = validate_adjacency(graph)
    n, certificate = _canonical_key(raw)
    return hashlib.sha256(n.to_bytes(8, "little") + certificate).hexdigest()


def has_unique_correspondence(raw):
    """A graph has a unique correspondence to its relabeling iff it is asymmetric."""
    _, group_size, exponent, _, _ = pynauty.autgrp(_nauty_graph(raw))
    return bool(group_size == 1 and exponent == 0)


def normalize_adjacency(raw):
    radius = float(np.max(np.abs(np.linalg.eigvalsh(np.asarray(raw, dtype=np.float64)))))
    if radius == 0:
        raise ValueError("Cannot normalize an edgeless graph by its spectral radius.")
    return (raw / radius).astype(np.float32)


def _graph_record(raw, family, name, split):
    return dict(raw=raw, adj=normalize_adjacency(raw), n=len(raw), family=family,
                name=name, graph_id=canonical_graph_id(raw), split=split,
                unique=has_unique_correspondence(raw))


def sample_erdos_renyi(n, rng, probability=(0.3, 0.7)):
    """Sample a connected Erdős–Rényi graph; redraw p on each attempt."""
    for _ in range(10_000):
        seed = int(rng.integers(2**31 - 1))
        graph = nx.gnp_random_graph(n, float(rng.uniform(*probability)), seed=seed)
        if nx.is_connected(graph):
            return nx.to_numpy_array(graph, dtype=np.float32)
    raise RuntimeError(f"Could not sample a connected Erdős–Rényi graph at n={n}.")


def sample_sbm(n, rng, within=0.8, between=0.2, blocks=(2, 4)):
    """Sample a connected block model, with two or four blocks by default."""
    for _ in range(10_000):
        seed = int(rng.integers(2**31 - 1))
        if tuple(blocks) == (2, 4):
            k = 4 if n % 4 == 0 and rng.random() < 0.5 else 2
        else:
            available = [k for k in blocks if 1 <= k <= n]
            if not available:
                raise ValueError(f"No block count is available at n={n}.")
            k = int(rng.choice(available))
        sizes = [n // k] * k
        sizes[-1] += n - sum(sizes)
        probabilities = np.full((k, k), between)
        np.fill_diagonal(probabilities, within)
        graph = nx.stochastic_block_model(sizes, probabilities.tolist(), seed=seed)
        if nx.is_connected(graph):
            return nx.to_numpy_array(graph, dtype=np.float32)
    raise RuntimeError(f"Could not sample a connected block-model graph at n={n}.")


def sample_regular(n, rng, degrees=(3, 4, 5)):
    available = [d for d in degrees if 2 <= d < n and (n * d) % 2 == 0]
    if not available:
        raise ValueError(f"No requested regular degree is valid at n={n}.")
    for _ in range(10_000):
        seed = int(rng.integers(2**31 - 1))
        graph = nx.random_regular_graph(int(rng.choice(available)), n, seed=seed)
        if nx.is_connected(graph):
            return nx.to_numpy_array(graph, dtype=np.float32)
    raise RuntimeError(f"Could not sample a connected regular graph at n={n}.")


def sample_tree(n, rng):
    graph = nx.from_prufer_sequence(rng.integers(0, n, size=n - 2).tolist())
    return nx.to_numpy_array(graph, dtype=np.float32)


def structured_graphs(n, split):
    """Named constructions assigned to separate train, validation, and test sets."""
    if n < 6:
        raise ValueError("Structured constructions require n >= 6; use include_structured=False.")
    if split == "train":
        graphs = {
            "circulant_1_2": nx.circulant_graph(n, [1, 2]),
            "circulant_1_3": nx.circulant_graph(n, [1, 3]),
            "circulant_1_2_3": nx.circulant_graph(n, [1, 2, 3]),
            "wheel": nx.wheel_graph(n), "path": nx.path_graph(n),
        }
        if n % 2 == 0:
            graphs["ladder"] = nx.ladder_graph(n // 2)
            graphs["complete_bipartite"] = nx.complete_bipartite_graph(n // 2, n // 2)
    elif split == "val":
        graphs = {
            "circulant_1_4": nx.circulant_graph(n, [1, 4]),
            "circulant_2_3": nx.circulant_graph(n, [2, 3]),
            "complete": nx.complete_graph(n),
        }
        if n % 2 == 0:
            graphs["cocktail_party"] = nx.complete_multipartite_graph(*([2] * (n // 2)))
            graphs["mobius_ladder"] = nx.circulant_graph(n, [1, n // 2])
    elif split == "test":
        graphs = {"cycle": nx.cycle_graph(n)}
        if n % 2 == 0:
            graphs["prism"] = nx.circular_ladder_graph(n // 2)
        factors = [d for d in range(2, math.isqrt(n) + 1) if n % d == 0]
        if factors:
            a, b = max(factors), n // max(factors)
            graphs["grid"] = nx.grid_2d_graph(a, b)
            if a >= 3:
                graphs["torus"] = nx.grid_2d_graph(a, b, periodic=True)
        if n & (n - 1) == 0:
            graphs["hypercube"] = nx.hypercube_graph(n.bit_length() - 1)
    else:
        raise ValueError(f"Unknown split: {split}.")
    return {name: graph for name, graph in graphs.items()
            if graph.number_of_nodes() == n and nx.is_connected(graph)}


def _allocate_available(requested, available):
    """Determines how to distribute graphs when the generator cannot produce enough distinct graphs.
    For example, suppose we request 400 training, 16 validation, and 64 test graphs, but only find 240 distinct graphs.
    The function distributes those 240 approximately proportionally to the requested counts, ensuring each split receives
    at least one graph if possible."""
    if available >= sum(requested.values()):
        return dict(requested)
    allocation = {split: 0 for split in requested}
    order = [split for split in ("val", "test", "train") if requested[split] > 0]
    for split in order[:available]:
        allocation[split] = 1
    for _ in range(available - sum(allocation.values())):
        eligible = [s for s in order if allocation[s] < requested[s]]
        split = min(eligible, key=lambda s: allocation[s] / requested[s])
        allocation[split] += 1
    return allocation


def _finish_pools(pools, manifest, families):
    """Records information about the generated datasets:
    - Number of graphs per split, size, and family.
    - Number of asymmetric graphs.
    - Total number of graphs per split.
    - A hash identifying the graph collection in each split, useful for reproducibility.
    It does not generate or modify any graphs.
    """
    manifest["counts"] = []
    ids = {}
    for split, by_size in pools.items():
        ids[split] = [r["graph_id"] for records in by_size.values() for r in records]
        for n, records in by_size.items():
            for family in families:
                selected = [r for r in records if r["family"] == family]
                manifest["counts"].append(dict(split=split, n=n, family=family,
                    graphs=len(selected), asymmetric=sum(r["unique"] for r in selected)))
    manifest["split_counts"] = {split: len(values) for split, values in ids.items()}
    manifest["split_hashes"] = {split: hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()
                                for split, values in ids.items()}
    return {**pools, "manifest": manifest}


def build_graph_pools(*, train_sizes=(16, 24, 32, 48), test_sizes=(16, 24, 32, 48, 64),
                      train_per_family=400, val_per_family=16, test_per_family=64,
                      seed=1701, include_structured=True, samplers=None,
                      max_draw_factor=50, allow_truncated=False):
    """This is the main dataset generation function. For every graph size and family, it:
    1. Generates graphs until the requested number of distinct graphs is reached.
    2. Uses nauty's canonical certificates to reject isomorphic duplicates.
    3. Randomly distributes the accepted graphs across training, validation, and testing.
    4. Records the actual dataset sizes.
    The structured graphs are reserved first so that randomly generated graphs cannot duplicate them.
    By default, the function raises an error if it cannot generate enough distinct graphs.
    """
    if samplers is None:
        samplers = {"random": sample_erdos_renyi, "sbm": sample_sbm,
                    "regular": sample_regular, "tree": sample_tree}
    if "structured" in samplers and include_structured:
        raise ValueError("Use another name for a custom sampler when include_structured=True.")
    sizes = {"train": tuple(sorted(set(train_sizes))), "val": tuple(sorted(set(train_sizes))),
             "test": tuple(sorted(set(test_sizes)))}
    counts = dict(train=train_per_family, val=val_per_family, test=test_per_family)
    if any(n < 2 for group in sizes.values() for n in group):
        raise ValueError("Graph sizes must be at least two.")
    if any(int(c) != c or c < 0 for c in counts.values()) or max_draw_factor < 1:
        raise ValueError("Counts must be nonnegative integers; max_draw_factor must be positive.")
    pools = {split: {n: [] for n in group} for split, group in sizes.items()}
    manifest = dict(seed=seed, canonical_backend="nauty", exclusions=[], truncations=[])
    seen = set()
    if include_structured:
        for split in ("test", "val", "train"):
            for n in sizes[split]:
                for name, graph in structured_graphs(n, split).items():
                    raw = validate_adjacency(graph)
                    key = _canonical_key(raw)
                    if key in seen:
                        manifest["exclusions"].append(dict(split=split, n=n, name=name,
                            reason="isomorphic_to_reserved_graph"))
                        continue
                    seen.add(key)
                    pools[split][n].append(_graph_record(raw, "structured", name, split))
    for n in sorted({n for group in sizes.values() for n in group}):
        for family_index, (family, sampler) in enumerate(samplers.items()):
            requested = {split: int(counts[split]) if n in sizes[split] else 0 for split in sizes}
            total = sum(requested.values())
            if total == 0:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, n, family_index]))
            accepted, draws = [], 0
            limit = max(200, int(max_draw_factor * total))
            while len(accepted) < total and draws < limit:
                raw = validate_adjacency(sampler(n, rng))
                if len(raw) != n:
                    raise ValueError(f"Sampler {family!r} returned {len(raw)} vertices, expected {n}.")
                draws += 1
                key = _canonical_key(raw)
                if key not in seen:
                    seen.add(key)
                    accepted.append(raw)
            allocation = _allocate_available(requested, len(accepted))
            if len(accepted) < total:
                manifest["truncations"].append(dict(n=n, family=family, requested=requested,
                                                     actual=allocation, draws=draws))
                message = f"{family} n={n}: found {len(accepted)}/{total} distinct graphs after {draws} draws."
                if not allow_truncated:
                    raise RuntimeError(message + " Request fewer graphs or set allow_truncated=True.")
                warnings.warn(message + " See manifest['counts'] for the actual denominators.", stacklevel=2)
            rng.shuffle(accepted)
            cursor = 0
            for split in ("val", "test", "train"):
                for raw in accepted[cursor:cursor + allocation[split]]:
                    pools[split][n].append(_graph_record(raw, family, family, split))
                cursor += allocation[split]
    families = tuple(samplers) + (("structured",) if include_structured else ())
    return _finish_pools(pools, manifest, families)


def build_pools_from_graphs(graphs_by_split):
    """Accept {'train': [...], 'val': [...], 'test': [...]} of arrays or NetworkX graphs."""
    if set(graphs_by_split) != {"train", "val", "test"}:
        raise ValueError("Provide train, val, and test lists, including empty lists if needed.")
    pools = {split: defaultdict(list) for split in graphs_by_split}
    seen = set()
    for split, graphs in graphs_by_split.items():
        for index, graph in enumerate(graphs):
            raw = validate_adjacency(graph)
            key = _canonical_key(raw)
            if key in seen:
                raise ValueError(f"{split}[{index}] is isomorphic to an earlier graph. Remove the duplicate.")
            seen.add(key)
            pools[split][len(raw)].append(_graph_record(raw, "custom", f"{split}_{index}", split))
    pools = {split: dict(sorted(values.items())) for split, values in pools.items()}
    return _finish_pools(pools, dict(source="custom", canonical_backend="nauty",
                                   exclusions=[], truncations=[]), ("custom",))

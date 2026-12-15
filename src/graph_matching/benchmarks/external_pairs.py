"""Noisy pairs from two published graph-alignment benchmarks, as evaluation pairs.

Neither benchmark's data is distributed with this package; each reader takes the folder of a
local copy.

- MultiMAGNA (Vijayan and Milenkovic, "Multiple Network Alignment via MultiMAGNA++", IEEE/ACM
  TCBB 2018): a yeast protein-interaction network of 1,004 proteins and 8,323 trusted
  interactions (yeast0), and five networks that add 5, 10, 15, 20 or 25% low-confidence
  interactions on the same proteins. Each pair matches yeast0 to one of them, as in the
  FUGAL and ChFGNN papers. The edge lists are those of the FUGAL release
  (github.com/idea-iitd/Fugal, data/real noise/MultiMagna), also copied in the ChFGNN
  repository (data/raw/MultiMagna); a folder holding the six files yeast{q}_Y2H1.txt is read.
- NGAB (Lagesse and Lelarge, "Graph Alignment for Benchmarking Graph Neural Networks and
  Learning Positional Encodings", 2025; MIT License): pairs of a graph and a copy with edges
  removed and added, released on the Hugging Face Hub
  (alagesse/graph-alignment-benchmark-data). The released validation splits are read:
  Erdos-Renyi graphs on 100 vertices of mean degree 8 at noise 0.12, subgraphs of CoraFull
  on 100 vertices at 0.18, ZINC molecules at 0.30 and AQSOL molecules at 0.15, each graph's
  noise level the one its authors released. A folder holding one subfolder per dataset, with
  val-base-graphs.safetensors, val-corrupted-graphs.safetensors and val-orders.safetensors,
  is read.

- Real graphs with uniform edge noise, as in T-GAE (He et al., LoG 2024) and FUGAL: the
  C. elegans neural network (453 vertices), the Arenas e-mail network (1,133), the network
  science co-authorship network (379) and the European road network (1,174), read from the
  edge lists of the FUGAL release (github.com/idea-iitd/Fugal, data/real). The second graph
  of a pair is the first with int(level * edges) changes, a uniformly random number of them
  edge additions and the others edge removals, at T-GAE's levels 0, 1% and 5%, five copies
  of each noisy level. T-GAE's code draws the changed vertex pairs with replacement and can
  add self-loops; here they are distinct vertex pairs without loops.
- Two graphs with real noise, as in FUGAL: the contact network of a high school (327
  vertices; Mastrandrea et al. 2015) and a vole trapping network (713 vertices; Davis et al.
  2015), each against versions that keep 99, 95, 90 or 80% of its edges on the same
  vertices. The edge lists are those of the FUGAL release (data/real noise); a folder
  holding contacts-prox-high-school-2013/ and mamalia-voles-plj-trapping/ is read.
- BA-500, as in S-GWL (Xu et al., NeurIPS 2019) and SIGMA (Liu et al., ICML 2021): ten
  power-law graphs on 500 vertices drawn as the S-GWL code draws its BA graphs
  (`networkx.powerlaw_cluster_graph(500, 40, 0.008)`), each against a copy with 5% more edges
  between uniformly random vertex pairs (without the loops the code can add).

In all of them, a vertex of the second graph is the same vertex of the first, so a pair here is
made as `make_case` makes one: A is the first graph relabeled by a random order drawn from
the seed, B the second graph, and the planted match maps vertex i of A to vertex order[i] of
B. The starting matrix T0 is drawn from the same seed. `unique` is True for every pair: as in
the papers these benchmarks come from, the vertex accuracy counts the given correspondence
even where automorphisms of a graph allow others (`asymmetric` records whether the first
graph has none).
"""
from pathlib import Path

import numpy as np

from ..data.graphs import has_unique_correspondence, normalize_adjacency
from ..data.pairs import haar_orthogonal

REAL_GRAPHS = {"inf-euroroad": "Euroroad", "arenas": "Arenas", "bio-celegans": "C. elegans",
               "ca-netscience": "NetScience"}
REAL_GRAPH_FILES = {"inf-euroroad": "inf-euroroad/inf-euroroad.txt",
                    "arenas": "arenas/in-arenas.txt",
                    "bio-celegans": "bio-celegans/bio-celegans.txt",
                    "ca-netscience": "ca-netscience/ca-netscience.txt"}
REAL_GRAPH_LEVELS = (0, 1, 5)

MULTIMAGNA_LEVELS = (5, 10, 15, 20, 25)
SNAPSHOT_GRAPHS = {
    "contacts-prox-high-school-2013": ("HighSchool", "contacts-prox-high-school-2013"),
    "mamalia-voles-plj-trapping": ("Voles", "mammalia-voles-plj-trapping")}
SNAPSHOT_LEVELS = (99, 95, 90, 80)
NGAB_DATASETS = {"erdos-renyi": "NGAB Erdős–Rényi (noise 0.12)",
                 "corafull": "NGAB CoraFull (noise 0.18)",
                 "zinc": "NGAB ZINC (noise 0.30)",
                 "aqsol": "NGAB AQSOL (noise 0.15)"}


def _pair(first, second, rng, *, family, name, case_id):
    """An evaluation pair of two binary graphs on the same vertices."""
    n = len(first)
    order = rng.permutation(n)
    A_raw = first[np.ix_(order, order)].astype(np.float32)
    B_raw = second.astype(np.float32)
    return dict(A=normalize_adjacency(A_raw), B=normalize_adjacency(B_raw), A_raw=A_raw,
                B_raw=B_raw, P=np.eye(n, dtype=np.float32)[order], T0=haar_orthogonal(n, rng),
                unique=True, asymmetric=has_unique_correspondence(first), n=n, family=family,
                name=name,
                graph_id=case_id, case_id=case_id)


def _edge_list(path, n):
    edges = np.loadtxt(path, dtype=np.int64, ndmin=2)
    M = np.zeros((n, n), dtype=np.float32)
    M[edges[:, 0], edges[:, 1]] = M[edges[:, 1], edges[:, 0]] = 1
    np.fill_diagonal(M, 0)
    return M


def multimagna_cases(folder, seed=6101):
    """The five MultiMAGNA pairs, yeast0 against yeast{5,...,25}."""
    paths = {q: Path(folder) / f"yeast{q}_Y2H1.txt" for q in (0, *MULTIMAGNA_LEVELS)}
    n = 1 + max(int(np.loadtxt(path, dtype=np.int64, ndmin=2).max()) for path in paths.values())
    base = _edge_list(paths[0], n)
    rng = np.random.default_rng(seed)
    return [_pair(base, _edge_list(paths[q], n), rng, family="MultiMAGNA",
                  name=f"yeast0 vs yeast{q}", case_id=f"multimagna-yeast{q}")
            for q in MULTIMAGNA_LEVELS]


def snapshot_cases(folder, graphs=tuple(SNAPSHOT_GRAPHS), levels=SNAPSHOT_LEVELS, seed=6501):
    """FUGAL's real-noise pairs: each full graph against its versions that keep `levels`
    percent of its edges, on the same vertices."""
    cases = []
    for graph in graphs:
        label, stem = SNAPSHOT_GRAPHS[graph]
        paths = {q: Path(folder) / graph / f"{stem}_{q}.txt" for q in (100, *levels)}
        n = 1 + max(int(np.loadtxt(path, dtype=np.int64, ndmin=2).max()) for path in paths.values())
        base = _edge_list(paths[100], n)
        rng = np.random.default_rng([seed, list(SNAPSHOT_GRAPHS).index(graph)])
        cases += [_pair(base, _edge_list(paths[q], n), rng, family=f"{label} ({q}% of edges)",
                        name=f"{stem} 100 vs {q}", case_id=f"snapshot-{label.lower()}-{q}")
                  for q in levels]
    return cases


def _ngab_graph(edge_index, n):
    M = np.zeros((n, n), dtype=np.float32)
    M[edge_index[0], edge_index[1]] = M[edge_index[1], edge_index[0]] = 1
    np.fill_diagonal(M, 0)
    return M


def ngab_cases(folder, datasets=tuple(NGAB_DATASETS), count=200, seed=6201):
    """The first `count` validation pairs of each NGAB dataset, in the order of their keys."""
    from safetensors.numpy import load_file

    cases = []
    for dataset in datasets:
        root = Path(folder) / dataset
        base, corrupted, orders = (load_file(root / f"val-{part}.safetensors")
                                   for part in ("base-graphs", "corrupted-graphs", "orders"))
        rng = np.random.default_rng([seed, list(NGAB_DATASETS).index(dataset)])
        for key in sorted(base, key=int)[:count]:
            n_first, n_second = (int(value) for value in orders[key])
            if n_first != n_second:
                raise ValueError(f"NGAB {dataset} pair {key} has graphs of different sizes.")
            cases.append(_pair(_ngab_graph(base[key], n_first),
                               _ngab_graph(corrupted[key], n_first), rng,
                               family=NGAB_DATASETS[dataset], name=f"{dataset} {key}",
                               case_id=f"ngab-{dataset}-{key}"))
    return cases


def _real_graph(path):
    """The undirected graph of an edge list, its vertices renumbered in order, without loops."""
    edges = np.loadtxt(path, dtype=np.int64, ndmin=2)[:, :2]
    vertices, renumbered = np.unique(edges, return_inverse=True)
    renumbered = renumbered.reshape(edges.shape)
    M = np.zeros((len(vertices), len(vertices)), dtype=np.float32)
    M[renumbered[:, 0], renumbered[:, 1]] = M[renumbered[:, 1], renumbered[:, 0]] = 1
    np.fill_diagonal(M, 0)
    return M


def _changed(M, additions, removals, rng):
    """M with `additions` new edges and `removals` of its edges, distinct and loop-free."""
    upper = np.transpose(np.triu_indices(len(M), 1))
    present = M[upper[:, 0], upper[:, 1]] > 0
    edges, absent = upper[present], upper[~present]
    M = M.copy()
    for (i, j), value in ((pair, 0) for pair in edges[rng.choice(len(edges), removals, replace=False)]):
        M[i, j] = M[j, i] = value
    for (i, j), value in ((pair, 1) for pair in absent[rng.choice(len(absent), additions, replace=False)]):
        M[i, j] = M[j, i] = value
    return M


def real_graph_cases(folder, graphs=tuple(REAL_GRAPHS), levels=REAL_GRAPH_LEVELS, copies=5,
                     seed=6301):
    """Each real graph against copies with uniform edge noise at each level (in percent of
    its edges), one copy at level 0; the largest graph comes first."""
    cases = []
    for index, graph in enumerate(graphs):
        base = _real_graph(Path(folder) / REAL_GRAPH_FILES[graph])
        edges = int(base.sum() // 2)
        for level in levels:
            for copy in range(copies if level else 1):
                rng = np.random.default_rng([seed, index, level, copy])
                changes = int(level / 100 * edges)
                additions = int(rng.integers(0, changes + 1))
                second = _changed(base, additions, changes - additions, rng)
                cases.append(_pair(base, second, rng, family=f"{REAL_GRAPHS[graph]} ({level}%)",
                                   name=f"{graph} {level}% copy {copy + 1}",
                                   case_id=f"real-{graph}-{level}-{copy}"))
    return cases


def ba_cases(count=10, n=500, noise=5, seed=6401):
    """S-GWL's BA-500 pairs: a power-law graph against a copy with `noise`% more edges."""
    import networkx as nx

    cases = []
    for index in range(count):
        rng = np.random.default_rng([seed, index])
        graph = nx.powerlaw_cluster_graph(n, 40, 0.02 * 200 / n, seed=int(rng.integers(2 ** 31)))
        base = nx.to_numpy_array(graph, nodelist=range(n), dtype=np.float32)
        second = _changed(base, int(noise / 100 * graph.number_of_edges()), 0, rng)
        cases.append(_pair(base, second, rng, family=f"BA-{n} (+{noise}% edges)",
                           name=f"ba-{n} {index + 1}", case_id=f"ba{n}-{index}"))
    return cases

"""S-GWL: scalable Gromov-Wasserstein learning for graph matching.

Xu, Luo and Carin, "Scalable Gromov-Wasserstein Learning for Graph Partitioning and Matching"
(NeurIPS 2019). Each graph is a cost matrix, half its adjacency matrix, with a vertex
distribution proportional to the degrees. Both graphs are split recursively: a
Gromov-Wasserstein barycenter with `clusters` vertices is learned for the two graphs, every
vertex joins the barycenter vertex it sends most mass to, and the parts are split again, up to
`levels` times, while a part has more than `max_part` vertices. Each pair of parts is then
matched by proximal-point Gromov-Wasserstein: every outer step solves an entropic transport
problem with a KL penalty to the previous plan, by a few Sinkhorn iterations. Inside a part,
a greedy pass assigns each vertex of the smaller side, in index order, the unassigned vertex
it sends most mass to (relative to that vertex's probability).

This module is written from the paper and follows the authors' code
(github.com/HongtengXu/s-gwl), which has no license; none of it is copied. Its order of
operations is kept, including the dual vector carried between outer steps and the
iteration counts the code sets from the part sizes. The settings are those of Skitsas et
al.'s comparison (github.com/constantinosskitsas/Framework_GraphAlignment), which FUGAL's
comparison uses, including its self-loop on isolated vertices so that every vertex has
mass. Two additions make a permutation of every pair: a part that only one graph reaches
is not matched by the code, and a part pair of unequal sizes leaves vertices unmatched;
those vertices are matched by the Hungarian algorithm on their degree differences.
`tests/test_new_baselines.py` compares the matched pairs with the authors' code.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..data.permutations import permutation_matrix

SGWL_SETTINGS = dict(beta=0.2, inner_iterations=2, outer_bound=1e-10, sinkhorn_bound=1e-30,
                     node_prior=1000.0, barycenter_iterations=4, barycenter_bound=1e-26,
                     clusters=2, levels=3, max_part=200)


def _sinkhorn(cost, p_s, p_t, a, previous, beta, bound, iterations):
    """Entropic transport with a KL penalty to `previous`; returns (plan, dual vector a)."""
    kernel = np.exp(-cost / beta) * previous
    error, step, b = np.inf, 0, None
    while error > bound and step < iterations:
        b = p_t / (kernel.T @ a)
        updated = p_s / (kernel @ b)
        error = np.abs(updated - a).sum() / np.abs(a).sum()
        a, step = updated, step + 1
    return (a @ b.T) * kernel, a


def gromov_wasserstein_plan(cost_s, cost_t, p_s, p_t, outer_iterations, settings, plan=None):
    """Proximal-point Gromov-Wasserstein plan between two cost matrices (column vectors p)."""
    if plan is None:
        plan = p_s @ p_t.T
    a = np.ones_like(p_s) / len(p_s)
    invariant = (((cost_s ** 2) @ p_s) + ((cost_t ** 2) @ p_t).T
                 + settings["node_prior"] * (p_s - p_t.T) ** 2)
    error, step = np.inf, 0
    while error > settings["outer_bound"] and step < outer_iterations:
        cost = invariant - 2 * (cost_s @ plan @ cost_t.T)
        updated, a = _sinkhorn(cost, p_s, p_t, a, plan, settings["beta"],
                               settings["sinkhorn_bound"], settings["inner_iterations"])
        error = np.abs(updated - plan).sum() / np.abs(plan).sum()
        plan, step = updated, step + 1
    return plan


def _barycenter_distribution(probabilities, size):
    """The code's barycenter distribution: the sorted vertex probabilities of each graph,
    interpolated at `size` points and summed."""
    points = np.linspace(0, 1, size)
    total = np.zeros(size)
    for p in probabilities:
        ordered = np.sort(p[:, 0])[::-1]
        total += np.interp(points, np.linspace(0, 1, len(ordered)), ordered)
    return (total / total.sum())[:, None]


def _split(costs, probabilities, settings):
    """One partition of the two graphs by a learned Gromov-Wasserstein barycenter.

    Returns a list over the barycenter's vertices of {graph: indices into that graph's part}.
    """
    centre = _barycenter_distribution(probabilities, settings["clusters"])
    outer = max(max(len(p) for p in probabilities), 200)
    plans = [p @ centre.T for p in probabilities]
    barycenter = np.diag(centre[:, 0])
    for _ in range(settings["barycenter_iterations"]):
        plans = [gromov_wasserstein_plan(cost, barycenter, p, centre, outer, settings, plan)
                 for cost, p, plan in zip(costs, probabilities, plans)]
        updated = sum(0.5 * (plan.T @ cost @ plan) for cost, plan in zip(costs, plans))
        updated = updated / (centre @ centre.T)
        error = np.abs(updated - barycenter).sum() / np.abs(barycenter).sum()
        barycenter = updated
        if not error > settings["barycenter_bound"]:
            break
    labels = [np.argmax(plan / centre[:, 0][None], axis=1) for plan in plans]
    return [{graph: np.flatnonzero(label == k) for graph, label in enumerate(labels)
             if (label == k).any()} for k in range(settings["clusters"])]


def _greedy_pairs(plan, p_s, p_t):
    """The code's greedy assignment of the smaller side; returns (source, target) index pairs."""
    pairs = []
    if plan.shape[0] >= plan.shape[1]:
        free = np.ones(plan.shape[0], dtype=bool)
        for t in range(plan.shape[1]):
            order = np.argsort(plan[:, t] / p_s[:, 0], kind="quicksort")[::-1]
            s = next(s for s in order if free[s])
            free[s] = False
            pairs.append((s, t))
    else:
        free = np.ones(plan.shape[1], dtype=bool)
        for s in range(plan.shape[0]):
            order = np.argsort(plan[s] / p_t[:, 0], kind="quicksort")[::-1]
            t = next(t for t in order if free[t])
            free[t] = False
            pairs.append((s, t))
    return pairs


def _graph(A):
    """Cost matrix (half the adjacency matrix, with a self-loop on isolated vertices) and
    the degree distribution as a column vector."""
    A = (np.asarray(A) > 0).astype(np.float64)
    isolated = A.sum(1) == 0
    A[isolated, isolated] = 1.0
    degrees = A.sum(1) + np.diag(A)  # a self-loop counts twice, as for NetworkX
    # The code stores each edge once and symmetrizes, so an edge costs 1/2 and a loop 1.
    cost = 0.5 * A
    cost[np.diag_indices(len(A))] = np.diag(A)
    return cost, (degrees / degrees.sum())[:, None]


def sgwl_pairs(A, B, **settings):
    """The (vertex of A, vertex of B) pairs that the authors' algorithm matches."""
    settings = {**SGWL_SETTINGS, **settings}
    graphs = [_graph(A), _graph(B)]
    parts = [[np.arange(len(A)), np.arange(len(B))]]
    final = []
    for _ in range(settings["levels"]):
        if not parts:
            break
        further = []
        for part in parts:
            costs = [graphs[g][0][np.ix_(idx, idx)] for g, idx in enumerate(part)]
            probabilities = [graphs[g][1][idx] / graphs[g][1][idx].sum() for g, idx in enumerate(part)]
            for children in _split(costs, probabilities, settings):
                if len(children) < 2:
                    continue  # Only one graph reaches this barycenter vertex.
                child = [part[g][children[g]] for g in range(2)]
                (further if max(map(len, child)) > settings["max_part"] else final).append(child)
        parts = further
    final += parts
    pairs = []
    for source, target in final:
        cost_s, cost_t = (graphs[g][0][np.ix_(idx, idx)] for g, idx in enumerate((source, target)))
        p_s, p_t = (graphs[g][1][idx] / graphs[g][1][idx].sum() for g, idx in enumerate((source, target)))
        plan = gromov_wasserstein_plan(cost_s, cost_t, p_s, p_t, max(len(source), len(target)),
                                       settings)
        pairs += [(source[s], target[t]) for s, t in _greedy_pairs(plan, p_s, p_t)]
    return pairs


def sgwl_match(A, B, **settings):
    """S-GWL, with unmatched vertices matched by Hungarian on degree differences."""
    pairs = sgwl_pairs(A, B, **settings)
    indices = np.full(len(A), -1)
    for s, t in pairs:
        indices[s] = t
    rows = np.flatnonzero(indices < 0)
    columns = np.setdiff1d(np.arange(len(B)), indices[indices >= 0])
    if len(rows):
        degrees_a, degrees_b = np.asarray(A).sum(1), np.asarray(B).sum(1)
        cost = np.abs(degrees_a[rows][:, None] - degrees_b[columns][None])
        _, chosen = linear_sum_assignment(cost)
        indices[rows] = columns[chosen]
    return permutation_matrix(indices)

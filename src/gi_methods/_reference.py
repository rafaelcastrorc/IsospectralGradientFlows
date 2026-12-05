"""Shared notebook definitions for standalone experiments."""
import copy
import dis
import functools
import types
import weakref
import importlib.metadata
import hashlib
import json
import math
import operator
import os
import pickle
import random
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import scipy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from scipy.optimize import linear_sum_assignment
from . import nauty as pynauty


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

def haar_orthogonal(n, rng):
    """Sample a Haar-distributed orthogonal matrix, with either determinant sign."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    signs = np.where(np.diag(r) < 0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float32)


def make_case(record, rng, case_id=None):
    n = record["n"]
    order = rng.permutation(n)
    p = np.eye(n, dtype=np.float32)[order]
    return dict(A=record["adj"][np.ix_(order, order)].copy(), B=record["adj"].copy(),
                A_raw=record["raw"][np.ix_(order, order)].copy(), B_raw=record["raw"].copy(),
                P=p, T0=haar_orthogonal(n, rng), unique=record["unique"], n=n,
                family=record["family"], name=record["name"], graph_id=record["graph_id"],
                case_id=case_id or record["graph_id"])


def sample_training_batch(records, batch_size, rng, balanced=True):
    """Sample new relabelings and starts; all records in a batch have the same size."""
    if not records or batch_size < 1 or len({r["n"] for r in records}) != 1:
        raise ValueError("Use a nonempty pool of one graph size and a positive batch size.")
    groups = defaultdict(list)
    for record in records:
        groups[record["family"]].append(record)
    families = sorted(groups)
    cases = []
    for _ in range(batch_size):
        source = groups[families[int(rng.integers(len(families)))]] if balanced else records
        cases.append(make_case(source[int(rng.integers(len(source)))], rng))
    return {key: np.stack([case[key] for case in cases]).astype(np.float32)
            for key in ("A", "B", "T0", "P", "unique")}


def make_evaluation_cases(split_pools, seed=3401):
    """Freeze one relabeling and one starting matrix per graph, shared by all methods."""
    rng = np.random.default_rng(seed)
    return [make_case(record, rng, case_id=f"n{n}-{record['family']}-{record['graph_id'][:16]}")
            for n in sorted(split_pools) for record in split_pools[n]]

def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer.")
    value = operator.index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _batch_inputs(A, B, theta, device=None, dtype=None):
    theta = torch.as_tensor(theta, device=device, dtype=dtype)
    if not theta.is_floating_point():
        theta = theta.float()

    A = torch.as_tensor(A, device=theta.device, dtype=theta.dtype)
    B = torch.as_tensor(B, device=theta.device, dtype=theta.dtype)

    if A.shape != B.shape or A.shape != theta.shape:
        raise ValueError("A, B, and theta0 must have identical shapes.")
    if theta.ndim not in (2, 3) or theta.shape[-2] != theta.shape[-1]:
        raise ValueError("Expected [n,n] or [batch,n,n] square matrices.")
    if theta.shape[-1] < 1:
        raise ValueError("Matrices must be nonempty.")

    unbatched = theta.ndim == 2
    if unbatched:
        A, B, theta = A[None], B[None], theta[None]

    return A, B, theta, unbatched


class LearnedFlowNetwork(nn.Module):
    """Predict an n x n correction matrix from both adjacency matrices,
    the current orthogonal matrix, and the normalized flow step.

    This architecture is also used for the second neural network,
    which corrects the final orthogonal matrix.
    """

    def __init__(self, width=32, depth=3, activation="tanh", seed=0):
        super().__init__()

        width = _positive_integer(width, "width")
        depth = _positive_integer(depth, "depth")

        self.activation = torch.tanh if activation == "tanh" else activation

        if not callable(self.activation):
            raise TypeError("activation must be 'tanh' or a callable such as torch.relu.")

        dimensions = [4] + [width] * depth + [1]
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()

        for layer, (input_dim, output_dim) in enumerate(
            zip(dimensions, dimensions[1:])
        ):
            scale = (
                0.02 if layer == len(dimensions) - 2 else 1.0
            ) / math.sqrt(7 * input_dim)

            self.weights.append(nn.Parameter(scale * torch.randn(
                7, output_dim, input_dim,
                generator=generator,
                dtype=torch.float32
            )))

            self.biases.append(nn.Parameter(
                torch.zeros(output_dim, dtype=torch.float32)
            ))

    @staticmethod
    def _aggregate(weight, bias, H, A, B):
        """Combine vertex-pair features with neighboring vertex features
        in both graphs and row, column, and global means.

        H has shape [batch, channels, n, n].
        """

        def mix(W, features):
            return torch.nn.functional.conv2d(
                features, W[:, :, None, None]
            )

        left, right = A[:, None], B[:, None]
        # Each of the seven operations has its own learned channel weights.
        # The first operates on each candidate vertex correspondence independently.
        Z = mix(weight[0], H)

        # Aggregate features from neighboring vertices in graph A, graph B,
        # and both graphs simultaneously.
        Z = Z + left @ mix(weight[1], H)
        Z = Z + mix(weight[2], H) @ right
        Z = Z + left @ mix(weight[3], H) @ right

        # Incorporate information from alternative correspondences involving
        # the same vertex in A, the same vertex in B, and all vertex pairs.
        Z = Z + mix(weight[4], H.mean(dim=-1, keepdim=True))
        Z = Z + mix(weight[5], H.mean(dim=-2, keepdim=True))
        Z = Z + mix(weight[6], H.mean(dim=(-2, -1), keepdim=True))

        return Z + bias[None, :, None, None]

    def forward(self, A, B, theta, step_fraction=1.0):
        scaled = math.sqrt(theta.shape[-1]) * theta

        # Input channels: scaled theta, positive entries,
        # negative-entry magnitudes, and normalized flow step.
        H = torch.stack((
            scaled,
            scaled.relu(),
            (-scaled).relu(),
            torch.ones_like(theta) * step_fraction
        ), dim=1)

        for layer, (weight, bias) in enumerate(
            zip(self.weights, self.biases)
        ):
            H = self._aggregate(weight, bias, H, A, B)

            if layer + 1 < len(self.weights):
                H = self.activation(H)

        return H[:, 0]


def cayley_step(theta, proposal, identity=None):
    """Apply a Cayley update to theta, preserving orthogonality
    up to floating-point error.
    """

    if (theta.ndim < 2 or theta.shape != proposal.shape
            or theta.shape[-1] != theta.shape[-2] or theta.shape[-1] == 0):
        raise ValueError("theta and proposal must be equal-shaped square matrices.")

    if identity is None:
        identity = torch.eye(
            theta.shape[-1],
            device=theta.device,
            dtype=theta.dtype
        )

    # Project the proposed movement onto the skew-symmetric generators.
    relative = theta.transpose(-2, -1) @ proposal
    omega = 0.5 * (relative - relative.transpose(-2, -1))

    # I - omega/2 is nonsingular for real skew-symmetric omega.
    # solve_ex avoids a GPU synchronization at each step; training checks for nonfinite values.
    rotation, _ = torch.linalg.solve_ex(
        identity - 0.5 * omega,
        identity + 0.5 * omega
    )

    return theta @ rotation

class ReferenceLearnedFlow(nn.Module):
    """Reference learned isospectral flow followed by a second neural
    network that corrects the final orthogonal matrix before permutation recovery.
    """

    def __init__(self, steps=30, flow_width=32, flow_depth=3,
                 recovery_width=32, recovery_depth=3, seed=0, checkpoint_steps=True,
                 flow_activation="tanh", recovery_activation="tanh"):
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.checkpoint_steps = bool(checkpoint_steps)
        self.flow = LearnedFlowNetwork(flow_width, flow_depth, flow_activation, seed=2 * int(seed))
        self.alpha = nn.Parameter(torch.ones(self.steps, dtype=torch.float32))
        self.beta = nn.Parameter(torch.ones(self.steps, dtype=torch.float32))
        self.recovery = LearnedFlowNetwork(recovery_width, recovery_depth, recovery_activation,
                                    seed=2 * int(seed) + 1)

    def flow_step(self, theta, A, B, identity, alpha, beta, fraction):
        correction = self.flow(A, B, theta, fraction)
        proposal = alpha * (A @ theta @ B) + beta * correction
        return cayley_step(theta, proposal, identity)

    def forward(self, A, B, theta0, return_path=True):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        path = []
        for k in range(self.steps):
            args = (theta, A, B, identity, self.alpha[k], self.beta[k], (k + 1) / self.steps)
            if self.checkpoint_steps and self.training and torch.is_grad_enabled():
                # Recompute hidden activations in backward to reduce GPU memory use.
                theta = checkpoint(self.flow_step, *args, use_reentrant=False,
                                   preserve_rng_state=True)
            else:
                theta = self.flow_step(*args)
            if return_path:
                path.append(theta)
        scores = theta + self.recovery(A, B, theta)
        output = {"theta": theta, "scores": scores}
        if return_path:
            output["path"] = torch.stack(path, dim=1)
        return {name: value[0] for name, value in output.items()} if unbatched else output

class ReferenceScoreNetwork(nn.Module):
    """The earlier scoring-only comparison: one network, with no flow steps."""

    def __init__(self, width=32, depth=3, activation="tanh", seed=0):
        super().__init__()
        self.steps = 0
        self.recovery = LearnedFlowNetwork(width, depth, activation, seed=2 * int(seed) + 1)

    def forward(self, A, B, theta0, return_path=True):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        output = {"theta": theta, "scores": theta + self.recovery(A, B, theta)}
        if return_path:
            output["path"] = theta.new_empty((theta.shape[0], 0, *theta.shape[1:]))
        return {name: value[0] for name, value in output.items()} if unbatched else output


class FixedFlow(nn.Module):
    """Fixed Cayley flow; penalty=0 uses only the graph-matching direction."""

    def __init__(self, steps=30, step_size=1.0, penalty=0.0):
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.step_size, self.penalty = float(step_size), float(penalty)
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        if not math.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError("penalty must be finite and nonnegative.")
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def forward(self, A, B, theta0, return_path=True):
        A, B, theta, unbatched = _batch_inputs(
            A, B, theta0, self._device_anchor.device, self._device_anchor.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        path = []
        for _ in range(self.steps):
            proposal = self.step_size * (A @ theta @ B - self.penalty * theta.clamp_max(0))
            theta = cayley_step(theta, proposal, identity)
            if return_path:
                path.append(theta)
        output = {"theta": theta, "scores": theta}
        if return_path:
            output["path"] = torch.stack(path, dim=1)
        return {name: value[0] for name, value in output.items()} if unbatched else output

def log_sinkhorn(scores, temperature=0.2, iterations=50):
    """Return log soft assignments after alternating row/column normalization."""
    if scores.ndim < 2 or scores.shape[-1] != scores.shape[-2] or scores.shape[-1] < 1:
        raise ValueError("Sinkhorn expects square score matrices.")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")
    iterations = _positive_integer(iterations, "iterations")
    z = scores / temperature
    for _ in range(iterations):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return z


def _loss_inputs(batch):
    A, B, P = batch["A"], batch["B"], batch["P"]
    if A.ndim != 3 or A.shape != B.shape or A.shape != P.shape:
        raise ValueError("A, B, and P must be equally shaped [batch,n,n] tensors.")
    n = A.shape[-1]
    if A.shape[-2] != n or n < 2:
        raise ValueError("Losses require square matrices with n >= 2.")
    unique = batch["unique"].reshape(-1).to(dtype=A.dtype, device=A.device)
    if unique.shape != (A.shape[0],):
        raise ValueError("unique must contain one mask value per graph pair.")
    denominator = B.square().sum(dim=(-2, -1)).clamp_min(torch.finfo(B.dtype).eps)
    return A, B, P, unique, denominator


def path_losses(path, batch):
    """Differentiable components; later flow steps have weights proportional to k²."""
    A, B, P, unique, denominator = _loss_inputs(batch)
    if path.ndim != 4 or path.shape[1] == 0 or path.shape[0] != A.shape[0] or path.shape[2:] != A.shape[1:]:
        raise ValueError("path must be [batch,steps,n,n] with at least one step.")
    n = A.shape[-1]
    weights = torch.square(torch.arange(1, path.shape[1] + 1, dtype=A.dtype, device=A.device))
    weights = weights / torch.sum(weights)
    residual = A[:, None] - (path @ B[:, None]) @ path.transpose(-2, -1)
    reconstruction = .5 * torch.sum(torch.square(residual), dim=(-2, -1)) / denominator[:, None]
    nonnegative = torch.sum(torch.square(path.clamp_max(0)), dim=(-2, -1)) / n
    supervision = torch.sum(torch.square(path - P[:, None]), dim=(-2, -1)) / (2 * n)
    # Symmetric graphs may have several correct permutations; do not enforce one label.
    supervision = supervision * unique[:, None]
    return {name: torch.mean(torch.sum(values * weights[None], dim=1))
            for name, values in (("path_reconstruction", reconstruction),
                                 ("path_nonnegative", nonnegative),
                                 ("path_supervision", supervision))}


def assignment_losses(scores, batch, temperature, iterations=50):
    """Differentiable graph error, entropy, and masked supervision on soft assignments."""
    A, B, P, unique, denominator = _loss_inputs(batch)
    if scores.shape != A.shape:
        raise ValueError("scores must have the same [batch,n,n] shape as A.")
    n = A.shape[-1]
    log_assignment = log_sinkhorn(scores, temperature, iterations)
    assignment = torch.exp(log_assignment)
    residual = A - (assignment @ B) @ assignment.transpose(-2, -1)
    reconstruction = torch.mean(.5 * torch.sum(torch.square(residual), dim=(-2, -1)) / denominator)
    entropy = torch.mean(-torch.sum(assignment * log_assignment, dim=(-2, -1)) / (n * math.log(n)))
    cross_entropy = -torch.sum(P * log_assignment, dim=(-2, -1)) / n
    supervision = torch.mean(unique * cross_entropy)
    return {"terminal_reconstruction": reconstruction, "terminal_entropy": entropy,
            "terminal_supervision": supervision}

def reference_flow_loss(output, batch, temperature):
    """Original joint objective for the flow and its second network."""
    parts = {**path_losses(output["path"], batch),
             **assignment_losses(output["scores"], batch, temperature)}
    loss = (parts["path_reconstruction"] + parts["path_nonnegative"]
            + parts["path_supervision"] + parts["terminal_reconstruction"]
            + 0.05 * parts["terminal_entropy"] + parts["terminal_supervision"])
    return loss, {name: value.detach() for name, value in {**parts, "loss": loss}.items()}


def reference_score_loss(output, batch, temperature):
    """Original terminal objective for the scoring-only network."""
    parts = {name: batch["A"].new_zeros(()) for name in
             ("path_reconstruction", "path_nonnegative", "path_supervision")}
    parts.update(assignment_losses(output["scores"], batch, temperature))
    loss = (parts["terminal_reconstruction"] + 0.05 * parts["terminal_entropy"]
            + parts["terminal_supervision"])
    return loss, {name: value.detach() for name, value in {**parts, "loss": loss}.items()}

def round_scores(scores):
    """Hungarian assignment maximizing the sum of selected scores."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite square matrix.")
    rows, columns = linear_sum_assignment(-scores)
    permutation = np.zeros_like(scores, dtype=np.float32)
    permutation[rows, columns] = 1
    return permutation


def verify_permutation(A, B, P):
    """Check a complete one-to-one assignment and exact matching of the raw graphs."""
    if P is None:
        return False
    A, B, P = np.asarray(A), np.asarray(B), np.asarray(P)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or B.shape != A.shape or P.shape != A.shape:
        return False
    if not (np.isin(P, [0, 1]).all() and np.all(P.sum(0) == 1) and np.all(P.sum(1) == 1)):
        return False
    return bool(np.array_equal(A, P @ B @ P.T))


def adjacency_mismatches(A, B, P):
    """Count disagreeing unordered vertex pairs after applying P."""
    return int(np.count_nonzero(np.triu(np.asarray(A) != P @ np.asarray(B) @ P.T, 1)))


def nauty_match(A, B):
    """Use canonical vertex orderings and verify the resulting permutation."""
    if np.shape(A) != np.shape(B):
        return None
    A, B = validate_adjacency(A, require_edge=False), validate_adjacency(B, require_edge=False)
    order_a = np.asarray(pynauty.canon_label(_nauty_graph(A)), dtype=int)
    order_b = np.asarray(pynauty.canon_label(_nauty_graph(B)), dtype=int)
    permutation = np.zeros_like(A, dtype=np.float32)
    permutation[order_a, order_b] = 1
    return permutation if verify_permutation(A, B, permutation) else None


def spectral_match(A, B, tolerance=1e-7):
    """Reference heuristic: eigenvector magnitudes, block alignment, then Hungarian."""
    if np.shape(A) != np.shape(B):
        return None
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    values_a, U = np.linalg.eigh(A)
    values_b, V = np.linalg.eigh(B)
    if not np.allclose(values_a, values_b, rtol=tolerance, atol=tolerance):
        return None
    left, _, right = np.linalg.svd(np.abs(U) @ np.abs(V).T)
    seed = left @ right
    coordinates = U.T @ seed @ V
    W = U.copy()
    start = 0
    threshold = tolerance * max(1.0, float(np.max(np.abs(values_b))))
    while start < len(B):
        end = start + 1
        while end < len(B) and abs(values_b[end] - values_b[start]) <= threshold:
            end += 1
        left, _, right = np.linalg.svd(coordinates[start:end, start:end])
        W[:, start:end] = U[:, start:end] @ (left @ right)
        start = end
    return round_scores(W @ V.T)

def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def output_scores(output):
    """A custom model can return scores directly, or a dict containing 'scores'."""
    scores = output if torch.is_tensor(output) else output["scores"]
    if not torch.is_tensor(scores):
        raise TypeError("The model must return a score tensor or {'scores': tensor, ...}.")
    return scores


def _forward_with_path(model, A, B, T0, *, return_path):
    if getattr(model, "supports_optional_path", False):
        return model(A, B, T0, return_path=return_path)
    return model(A, B, T0)


def model_dtype(model):
    for value in list(model.parameters()) + list(model.buffers()):
        if value.is_floating_point():
            return value.dtype
    return torch.float32


def result_row(case, method, seed, permutation, seconds, parameters=0):
    return dict(
        method=method, seed=seed, case_id=case["case_id"], graph_id=case["graph_id"],
        family=case["family"], n=case["n"], name=case["name"],
        correct=verify_permutation(case["A_raw"], case["B_raw"], permutation),
        mismatched_edges=(None if permutation is None else
                          adjacency_mismatches(case["A_raw"], case["B_raw"], permutation)),
        seconds=seconds, parameters=parameters,
    )


@torch.inference_mode()
def evaluate_model(model, cases, device, *, name="model", seed=0, batch_size=16,
                   loss_fn=None, loss_temperature=None, measure_matches=True):
    """Evaluate matches and optionally measure the objective on the same forward pass."""
    if (loss_fn is None) != (loss_temperature is None):
        raise ValueError("Supply both the loss function and its evaluation temperature.")
    if not measure_matches and loss_fn is None:
        raise ValueError("Loss-only evaluation requires a loss function.")
    if not cases or batch_size < 1:
        raise ValueError("Provide nonempty evaluation cases and a positive batch_size.")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be distinct.")
    device = torch.device(device)
    groups = defaultdict(list)
    for case in cases:
        groups[case["n"]].append(case)
    training = model.training
    model.to(device).eval()
    dtype = model_dtype(model)
    parameters = sum(p.numel() for p in model.parameters())
    rows = []
    loss_sum = 0.0
    return_path = loss_fn is not None and getattr(loss_fn, "requires_path", True)
    try:
        for n, group in sorted(groups.items()):
            for start in range(0, len(group), batch_size):
                selected = group[start:start + batch_size]
                synchronize(device)
                started = time.perf_counter()
                A, B, T0 = (torch.as_tensor(np.stack([case[key] for case in selected]),
                                            dtype=dtype, device=device)
                             for key in ("A", "B", "T0"))
                output = _forward_with_path(model, A, B, T0, return_path=return_path)
                if loss_fn is not None:
                    # Weight the last, smaller batch by its pair count.
                    batch = {"A": A, "B": B, "T0": T0}
                    for key in ("P", "unique"):
                        batch[key] = torch.as_tensor(
                            np.stack([case[key] for case in selected]), dtype=dtype, device=device
                        )
                    result = loss_fn(output, batch, loss_temperature)
                    loss = result[0] if isinstance(result, tuple) else result
                    if loss.ndim != 0:
                        raise ValueError(f"Expected a scalar evaluation loss at n={n}.")
                    loss_value = float(loss)
                    if not math.isfinite(loss_value):
                        raise FloatingPointError(f"Nonfinite evaluation loss at n={n}.")
                    loss_sum += loss_value * len(selected)
                if not measure_matches:
                    continue
                scores = output_scores(output)
                if scores.shape != A.shape:
                    raise ValueError(f"Expected scores of shape {tuple(A.shape)}, got {tuple(scores.shape)}.")
                scores = scores.cpu().numpy()
                synchronize(device)
                model_seconds = (time.perf_counter() - started) / len(selected)
                for case, matrix in zip(selected, scores):
                    started = time.perf_counter()
                    permutation = round_scores(matrix) if np.isfinite(matrix).all() else None
                    row = result_row(case, name, seed, permutation, 0.0, parameters)
                    row["seconds"] = model_seconds + time.perf_counter() - started
                    row["timing"] = "batch_amortized"
                    row["finite_scores"] = bool(np.isfinite(matrix).all())
                    rows.append(row)
    finally:
        model.train(training)
    frame = pd.DataFrame(rows)
    if loss_fn is not None:
        frame.attrs["objective_loss"] = loss_sum / len(cases)
    return frame


def evaluate_solver(solver, cases, *, name, seed=0):
    """A nonlearned solver receives raw A and B and returns a permutation."""
    rows = []
    for case in cases:
        started = time.perf_counter()
        permutation = solver(case["A_raw"], case["B_raw"])
        row = result_row(case, name, seed, permutation, 0.0)
        row["seconds"] = time.perf_counter() - started
        row["timing"] = "single_pair_cpu"
        rows.append(row)
    return pd.DataFrame(rows)


def validation_score(rows):
    """Equal weight per nonempty graph-family/size cell, as in the GPU report."""
    if rows.empty:
        raise ValueError("Validation needs at least one graph pair.")
    return float(rows.groupby(["family", "n"])["correct"].mean().mean())


def result_tables(rows):
    """Include denominators; keep results for separate training seeds separate."""
    if rows.empty:
        raise ValueError("No results to summarize.")
    if rows.duplicated(["method", "seed", "case_id"]).any():
        raise ValueError("Duplicate method/seed/case rows would count a pair twice.")
    tables = {}
    for name, extra in (("overall", []), ("by_family", ["family"]),
                        ("by_size", ["n"]), ("by_family_size", ["family", "n"])):
        grouped = rows.groupby(["method", "seed", *extra], as_index=False).agg(
            correct=("correct", "sum"), pairs=("correct", "size"),
            mean_seconds=("seconds", "mean"), parameters=("parameters", "first"))
        grouped["percent"] = 100 * grouped["correct"] / grouped["pairs"]
        tables[name] = grouped
    tables["macro"] = tables["by_family_size"].groupby(["method", "seed"], as_index=False).agg(
        macro_percent=("percent", "mean"), family_size_cells=("percent", "size"))
    return tables


def select_fixed_flow(validation_cases, device, *, name, steps=30,
                      step_sizes=(0.25, 1.0, 4.0), penalties=(0.0,), batch_size=16):
    """Choose fixed-flow hyperparameters on validation cases only."""
    trials, best_model, best_score = [], None, -1.0
    for step_size in step_sizes:
        for penalty in penalties:
            model = FixedFlow(steps=steps, step_size=step_size, penalty=penalty).to(device)
            rows = evaluate_model(model, validation_cases, device, name=name, batch_size=batch_size)
            score = validation_score(rows)
            trials.append(dict(method=name, steps=steps, step_size=step_size,
                               penalty=penalty, validation_macro=score))
            if score > best_score:
                best_score, best_model = score, model
    if best_model is None:
        raise ValueError("Provide at least one step size and penalty to compare.")
    return best_model, pd.DataFrame(trials)

import ast
import inspect
import textwrap


def _data_fingerprint(train_pools, validation_cases):
    """Bind a resumed run to the same training order and frozen validation inputs."""
    digest = hashlib.sha256()

    def add(record, metadata, arrays):
        digest.update(json.dumps([record[key] for key in metadata]).encode())
        for key in arrays:
            array = np.ascontiguousarray(record[key])
            digest.update(f"{key}:{array.shape}:{array.dtype}".encode())
            digest.update(array.tobytes())

    for n in sorted(train_pools):
        for record in train_pools[n]:
            add(record, ("graph_id", "family", "unique"), ("raw", "adj"))
    for case in validation_cases:
        add(case, ("case_id", "family", "unique"), ("A", "B", "A_raw", "B_raw", "P", "T0"))
    return digest.hexdigest()


def _random_states():
    numpy_state = np.random.get_state()
    state = dict(
        python=random.getstate(), torch=torch.get_rng_state(),
        numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
    )
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_random_states(state, *, backend_changed=False):
    random.setstate(state["python"])
    name, values, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, gaussian, cached))

    def restore(set_state, saved, label, *args):
        try:
            set_state(saved.cpu(), *args)
        except RuntimeError:
            if not backend_changed:
                raise
            warnings.warn(f"Could not restore the {label} RNG format. Using the seeded RNG.")

    restore(torch.set_rng_state, state["torch"], "CPU")
    if "cuda" in state and torch.cuda.is_available():
        # A checkpoint may come from a machine with a different number of GPUs.
        for index, value in enumerate(state["cuda"][:torch.cuda.device_count()]):
            restore(torch.cuda.set_rng_state, value, f"CUDA device {index}", index)
    if "mps" in state and torch.backends.mps.is_available():
        restore(torch.mps.set_rng_state, state["mps"], "MPS")


def _cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _checkpoint_to_cpu(value):
    """Serialize model and optimizer tensors independently of the training device."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _checkpoint_to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_checkpoint_to_cpu(item) for item in value)
    return value


def _save_checkpoint(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)

# Do not use source filenames or memory addresses in experiment identifiers.
_LIBRARY_ROOTS = {"torch", "numpy", "scipy", "networkx", "pandas", "pynauty", "IPython"}
_MODULE_INTERNALS = set(nn.Module().__dict__) - {"training"}


def _library_identity(module_name):
    root = module_name.split(".")[0]
    if root in sys.stdlib_module_names or root == "builtins":
        return root, sys.version.split()[0]
    module = sys.modules.get(root)
    version = getattr(module, "__version__", None)
    if version is None:
        try:
            version = importlib.metadata.version(root)
        except importlib.metadata.PackageNotFoundError:
            version = None
    return root, str(version)


def _fingerprint(*objects, portable=False, model_class=None):
    """Hash code, configuration, and tensor values without executing user code.

    Python functions include referenced globals, defaults and closures. Unsupported
    opaque objects raise an error rather than risk reusing an unrelated checkpoint.
    """
    active = set()

    def library_key(module_name):
        if portable:
            return module_name.split(".")[0]
        return _library_identity(module_name)

    def source_key(function):
        if not portable:
            return encode(function.__code__)
        # Omit bytecode, source locations, and empty AST fields added by newer Python versions.
        def syntax(node):
            if isinstance(node, ast.AST):
                return [type(node).__name__, [
                    [name, syntax(value)] for name, value in ast.iter_fields(node)
                    if value is not None and value != []
                ]]
            if isinstance(node, list):
                return [syntax(value) for value in node]
            return encode(node)

        try:
            source = inspect.getsource(function)
        except (OSError, TypeError) as exc:
            raise ValueError(f"Define {function.__qualname__} in a notebook cell or Python file "
                             "so its source can be fingerprinted for transfer.") from exc
        return syntax(ast.parse(textwrap.dedent(source)))

    def tensor_key(value):
        if value.layout != torch.strided:
            raise TypeError("Experiment identification requires dense initial tensors.")
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return [str(value.dtype), list(value.shape), hashlib.sha256(data.tobytes()).hexdigest()]

    def global_names(code):
        names = {instruction.argval for instruction in dis.get_instructions(code)
                 if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                names.update(global_names(constant))
        return names

    def external_module_attributes(code, namespace):
        values = {}
        instructions = list(dis.get_instructions(code))
        for i, instruction in enumerate(instructions[:-1]):
            if instruction.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
                continue
            module = namespace.get(instruction.argval)
            if not isinstance(module, types.ModuleType):
                continue
            root = module.__name__.split(".")[0]
            if root in _LIBRARY_ROOTS or root in sys.stdlib_module_names:
                continue
            next_instruction = instructions[i + 1]
            if next_instruction.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                name = next_instruction.argval
                if name in vars(module):
                    values[f"{instruction.argval}.{name}"] = vars(module)[name]
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                values.update(external_module_attributes(constant, namespace))
        return values

    def encode(value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, np.generic):
            return [str(value.dtype), encode(value.item())]
        if isinstance(value, (bytes, bytearray)):
            return ["bytes", bytes(value).hex()]
        if value is Ellipsis or value is NotImplemented:
            return ["constant", repr(value)]
        if isinstance(value, complex):
            return ["complex", value.real, value.imag]
        if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format, Path, np.dtype)):
            return [type(value).__name__, str(value)]
        if isinstance(value, range):
            return ["range", value.start, value.stop, value.step]
        if isinstance(value, slice):
            return ["slice", encode(value.start), encode(value.stop), encode(value.step)]
        if torch.is_tensor(value):
            return ["tensor", *tensor_key(value), bool(value.requires_grad)]
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object arrays cannot identify an experiment.")
            return ["array", str(value.dtype), list(value.shape),
                    hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()]
        if isinstance(value, types.ModuleType):
            root = value.__name__.split(".")[0]
            identity = library_key(value.__name__)
            if root in _LIBRARY_ROOTS or root in sys.stdlib_module_names or root == "builtins":
                return ["module", value.__name__, identity]
            source = getattr(value, "__file__", None)
            if source and Path(source).is_file():
                with Path(source).open("rb") as handle:
                    return ["module", value.__name__, identity, hashlib.file_digest(handle, "sha256").hexdigest()]
            if _library_identity(value.__name__)[1] != "None":
                return ["module", value.__name__, identity]
            raise TypeError(f"Cannot identify external module {value.__name__!r}.")
        if isinstance(value, np.ufunc):
            return ["numpy.ufunc", value.__name__, library_key("numpy") if portable else np.__version__]
        if isinstance(value, weakref.ReferenceType):
            return ["weakref", encode(value())]
        if isinstance(value, np.random.Generator):
            return ["numpy_generator", encode(value.bit_generator.state)]
        if isinstance(value, torch.Generator):
            return ["torch_generator", str(value.device), encode(value.get_state())]

        key = id(value)
        if key in active:
            return ["recursive", getattr(value, "__qualname__", type(value).__qualname__)]
        active.add(key)
        try:
            if isinstance(value, (tuple, list, torch.Size)):
                return [type(value).__name__, [encode(v) for v in value]]
            if isinstance(value, (set, frozenset)):
                return [type(value).__name__, sorted((encode(v) for v in value),
                                                     key=lambda v: json.dumps(v, sort_keys=True))]
            if isinstance(value, dict):
                return ["dict", [[encode(k), encode(v)] for k, v in value.items()]]
            if isinstance(value, types.CodeType):
                return ["code", value.co_code.hex(), encode(value.co_consts),
                        list(value.co_names), list(value.co_varnames), list(value.co_freevars),
                        list(value.co_cellvars), value.co_argcount, value.co_posonlyargcount,
                        value.co_kwonlyargcount, value.co_flags,
                        getattr(value, "co_exceptiontable", b"").hex()]
            if isinstance(value, functools.partial):
                return ["partial", encode(value.func), encode(value.args), encode(value.keywords)]
            if isinstance(value, (staticmethod, classmethod)):
                return [type(value).__name__, encode(value.__func__)]
            if isinstance(value, property):
                return ["property", encode(value.fget), encode(value.fset), encode(value.fdel)]
            if isinstance(value, types.MethodType):
                return ["method", encode(value.__func__), encode(value.__self__)]
            if isinstance(value, nn.Module):
                attributes = {k: v for k, v in vars(value).items()
                              if k not in _MODULE_INTERNALS and k != "training"}
                hooks = {k: v for k, v in vars(value).items() if "hook" in k and v}
                # A path-storage upgrade can verify the same state against its previous class.
                cls = model_class if model_class is not None and value is objects[0] else type(value)
                return ["model", encode(cls), encode(attributes), encode(hooks),
                        encode(list(value._parameters.items())),
                        encode(list(value._buffers.items())),
                        encode(list(value._modules.items())),
                        encode(value._non_persistent_buffers_set)]

            module = getattr(value, "__module__", None)
            name = getattr(value, "__qualname__", getattr(value, "__name__", None))
            root = module.split(".")[0] if module else None
            if module and name and (root in _LIBRARY_ROOTS or root in sys.stdlib_module_names
                                    or root == "builtins"):
                # Python 3.13 moved the public Path class into an internal module.
                if portable and root == "pathlib":
                    module = root
                return ["library", module, name, library_key(module)]
            if isinstance(value, types.FunctionType):
                dependencies = {name: value.__globals__[name]
                                for name in sorted(global_names(value.__code__))
                                if name in value.__globals__}
                return ["function", value.__qualname__, source_key(value),
                        encode(value.__defaults__), encode(value.__kwdefaults__),
                        encode(tuple(cell.cell_contents for cell in value.__closure__ or ())),
                        encode(dependencies),
                        encode(external_module_attributes(value.__code__, value.__globals__))]
            if isinstance(value, type):
                ignored = {"__dict__", "__weakref__", "__doc__", "__module__", "__annotations__"}
                if portable:
                    # Python 3.13 adds class metadata derived from source; methods carry the logic.
                    ignored.update({"__firstlineno__", "__static_attributes__"})
                attributes = {k: v for k, v in vars(value).items()
                              if k not in ignored}
                return ["class", value.__qualname__, encode(value.__bases__), encode(attributes)]
            if isinstance(value, (types.BuiltinFunctionType, types.BuiltinMethodType)) and name and module:
                return ["builtin", module, name, library_key(module)]
            if hasattr(value, "__dict__"):
                return ["object", encode(type(value)), encode(vars(value))]
            raise TypeError(f"Cannot identify experiment value of type {type(value).__name__}.")
        finally:
            active.remove(key)

    encoded = json.dumps(encode(objects), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _optimizer_fingerprint(optimizer, model, *, portable=False):
    names = {id(parameter): name for name, parameter in model.named_parameters()}

    def options(values):
        settings = {key: value for key, value in values.items() if key != "params"}
        if portable:
            # Kernel selection can vary by device. A missing legacy Adam flag means False.
            settings.pop("foreach", None)
            settings.pop("fused", None)
            if settings.get("decoupled_weight_decay") is False:
                settings.pop("decoupled_weight_decay")
        return dict(sorted(settings.items())) if portable else settings

    groups = []
    for group in optimizer.param_groups:
        settings = options(group)
        settings["params"] = [names[id(parameter)] for parameter in group["params"]]
        groups.append(settings)
    if optimizer.state:
        raise ValueError("Pass a fresh optimizer to fit; its state is restored from a matching checkpoint.")
    return _fingerprint(type(optimizer), options(optimizer.defaults), groups, portable=portable)


def _backend_identity(device):
    """Record the runtime used for training or evaluation."""
    return dict(device=device.type, torch=str(torch.__version__), numpy=np.__version__,
                scipy=scipy.__version__, networkx=nx.__version__, pynauty=pynauty.__version__,
                python=sys.version.split()[0],
                deterministic=torch.are_deterministic_algorithms_enabled(),
                matmul_precision=torch.get_float32_matmul_precision(),
                cuda_devices=torch.cuda.device_count() if device.type == "cuda" else 0,
                cuda_tf32=torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None,
                cudnn_tf32=torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None,
                cudnn_deterministic=torch.backends.cudnn.deterministic if device.type == "cuda" else None,
                cudnn_benchmark=torch.backends.cudnn.benchmark if device.type == "cuda" else None)

def _checkpoint_matches_run(saved_settings, settings):
    saved_portable = saved_settings.get("portable_resume")
    if saved_portable is not None:
        return saved_portable in (
            settings["portable_resume"], settings["portable_v3"],
            settings["portable_v2"], settings["portable_v1"]
        )
    # Runtime-bound checkpoints also require the original environment and component hashes.
    return saved_settings == {
        **{key: value for key, value in settings.items()
           if key not in {"portable_resume", "portable_v1", "portable_v2", "portable_v3",
                          "previous_model_fingerprint"}},
        "model_fingerprint": settings["previous_model_fingerprint"],
        "training_fingerprint": saved_settings.get("training_fingerprint"),
    }


def _find_training_checkpoint(run_root, run_dir, settings, incoming, *, allow_new_trial):
    """Choose the newest compatible checkpoint, preferring the local copy at equal steps."""
    local = run_dir / "latest.pt"
    candidates = [local] if local.is_file() else []
    candidates.extend(sorted(run_root.glob("*/latest.pt")))
    explicit = None
    imported = set()
    if incoming is not None:
        source = Path(incoming).expanduser()
        if source.is_file():
            explicit = source
            paths = [source]
        elif source.is_dir():
            paths = sorted(source.rglob("latest.pt"))
            if not paths:
                raise FileNotFoundError(f"No latest.pt training checkpoints in {source}")
        else:
            raise FileNotFoundError(f"Resume input missing: {source}")
        imported = {path.resolve() for path in paths}
        candidates.extend(paths)

    found_import = False
    selected, selected_path = None, None
    for path in dict.fromkeys(path.resolve() for path in candidates):
        direct = path == local.resolve() or (explicit is not None and path == explicit.resolve())
        sidecar = path.parent / "settings.json"
        if not direct and sidecar.is_file():
            # A session can stop while writing the sidecar. latest.pt is self-contained.
            try:
                hint = json.loads(sidecar.read_text())
            except json.JSONDecodeError:
                hint = None
            if isinstance(hint, dict) and not _checkpoint_matches_run(hint, settings):
                continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        saved_settings = checkpoint.get("settings")
        if not isinstance(saved_settings, dict) or "optimizer" not in checkpoint:
            if direct:
                raise ValueError(f"{path} has no training state. Transfer latest.pt to resume.")
            continue
        if not _checkpoint_matches_run(saved_settings, settings):
            if direct:
                raise ValueError(
                    f"{path} does not match this model, loss, optimizer, data, or training settings. "
                    "For a legacy checkpoint, open it on the original runtime to migrate it."
                )
            continue
        if checkpoint.get("experiment_id") != _fingerprint(saved_settings.get("portable_resume", saved_settings)):
            raise ValueError(f"Checkpoint experiment identity does not match its settings: {path}")
        found_import |= path in imported
        if selected is None or checkpoint["step"] > selected["step"]:
            selected, selected_path = checkpoint, path

    if incoming is not None and not found_import and not allow_new_trial:
        raise ValueError(f"No compatible training checkpoint in {incoming}. "
                         "Use the same experiment settings as the source run.")
    return selected, selected_path


def _resolve_activation_checkpointing(model, device, policy, largest_batch_elements):
    """Resolve the execution policy without adding it to model or experiment identity."""
    if policy not in {"auto", "on", "off"}:
        raise ValueError("activation_checkpointing must be auto, on, or off.")
    if not getattr(model, "supports_activation_checkpointing", False):
        if policy != "auto":
            raise ValueError("This model does not expose activation checkpointing controls.")
        return None
    if policy != "auto":
        return policy == "on"
    if device.type != "cuda":
        return True
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Leave room for allocator workspaces and other processes. The OOM retry covers
    # estimates that are too low and memory pressure that changes after this query.
    required = max(24 * 1024**3, 2 * model.activation_memory_estimate(largest_batch_elements))
    return free_bytes < required


def _training_execution(device, provider_name, policy, enabled):
    execution = dict(provider=provider_name, activation_checkpointing=dict(policy=policy, enabled=enabled))
    if device.type == "cuda":
        preferred_linalg = getattr(torch.backends.cuda, "preferred_linalg_library", None)
        execution.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                         linalg_backend=preferred_linalg().name.lower() if preferred_linalg else None)
    return execution


def _gradients_with_oom_retry(compute_gradients, optimizer, checkpoint_activations, retry_cuda_oom):
    """Retry a failed gradient pass before the caller updates the optimizer."""
    if not retry_cuda_oom:
        return compute_gradients(checkpoint_activations), False
    state = _random_states()
    try:
        return compute_gradients(checkpoint_activations), False
    except torch.cuda.OutOfMemoryError:
        pass
    # Leave the exception handler so the failed graph can be released. Clear any
    # partial gradients and replay the exact same batch and RNG state.
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    _restore_random_states(state)
    return compute_gradients(True), True


def fit(model, loss_fn, train_pools, validation_cases, *, device,
        output_dir, name="learned_flow", seed=0, updates=20_000,
        learning_rate=3e-4, lr_min_fraction=0.05, batch_max=32, batch_elements=32768,
        temperature_start=0.5, temperature_end=0.1, gradient_clip=1.0,
        validate_every=1000, checkpoint_every=250, log_every=50,
        evaluation_batch_size=16, optimizer=None, resume_from=None, allow_new_trial=False,
        report_loss_curve=None, activation_checkpointing="auto", provider_name=None):
    """Train any model and loss callable; restore the best validation weights.

    model(A, B, T0) may return a score tensor or a dict containing scores.
    loss_fn(output, batch, temperature) returns a scalar, or (scalar, metrics).
    Construct the same initial model to resume. Pass latest.pt or its parent run tree.
    Supply report_loss_curve to record fixed-temperature loss diagnostics on both splits.
    Activation checkpointing can be automatic, enabled, or disabled on supported models.
    """
    device = torch.device(device)
    run_root = Path(output_dir)
    sizes = sorted(n for n, records in train_pools.items() if records)
    if not sizes or not validation_cases:
        raise ValueError("Training and validation sets must be nonempty.")
    for value in (updates, batch_max, batch_elements, validate_every, checkpoint_every,
                  log_every, evaluation_batch_size):
        if int(value) != value or value < 1:
            raise ValueError("Training counts and intervals must be positive integers.")
    if (learning_rate <= 0 or not 0 <= lr_min_fraction <= 1 or gradient_clip <= 0
            or temperature_start <= 0 or temperature_end <= 0):
        raise ValueError("Use positive learning rate, gradient clip, and temperatures.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    dtype = model_dtype(model)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    run_settings = dict(updates=updates, base_lrs=base_lrs, lr_min_fraction=lr_min_fraction,
                        batch_max=batch_max, batch_elements=batch_elements,
                        temperature_start=temperature_start, temperature_end=temperature_end,
                        gradient_clip=gradient_clip, seed=seed, dtype=str(dtype),
                        validate_every=validate_every, checkpoint_every=checkpoint_every,
                        log_every=log_every, evaluation_batch_size=evaluation_batch_size,
                        data_fingerprint=_data_fingerprint(train_pools, validation_cases))
    portable_resume = dict(
        version=4, **run_settings,
        model_fingerprint=_fingerprint(model, portable=True),
        loss_fingerprint=_fingerprint(loss_fn, portable=True),
        optimizer_fingerprint=_optimizer_fingerprint(optimizer, model, portable=True),
        training_fingerprint=_fingerprint(fit, sample_training_batch,
                                          evaluate_model, validation_score, portable=True),
    )
    # Reconstruct the verified predecessor with the same initial weights. Checking its
    # full fingerprint keeps different widths, seeds, losses, and implementations distinct.
    predecessor = vars(type(model)).get("checkpoint_predecessor")
    previous_model = predecessor(model) if predecessor is not None else model
    previous_class = vars(type(previous_model)).get("previous_checkpoint_class", type(previous_model))
    portable_v1 = dict(
        version=1, **run_settings,
        model_fingerprint=_fingerprint(previous_model, portable=True, model_class=previous_class),
        loss_fingerprint=portable_resume["loss_fingerprint"],
        optimizer_fingerprint=portable_resume["optimizer_fingerprint"],
        # The published v1 update schedule and numerics match this path-storage-only upgrade.
        training_fingerprint="a01b77d17f094864b6a92b96a63e7500ce1fbdc4233db2c7e555ccb73d922b9f",
    )
    # Published trainer fingerprints pair with the predecessor model. Version 3
    # introduced loss diagnostics, and version 2 checkpoints still carry validation accuracy.
    portable_v3 = {
        **portable_resume,
        "version": 3,
        "model_fingerprint": _fingerprint(previous_model, portable=True),
        "training_fingerprint": "4fbd3817ecb7901c13ea1c7376812ca535839a820b81bada8f70957111897f6d",
    }
    portable_v2 = {
        **portable_v3,
        "version": 2,
        "training_fingerprint": "f1a5d19e94797873126dbe469cc792d637f7631075e4a306f87dc2fc372277bb",
    }
    backend = _backend_identity(device)
    largest_batch_elements = max(max(1, min(batch_max, batch_elements // n**2)) * n**2 for n in sizes)
    checkpoint_activations = _resolve_activation_checkpointing(
        model, device, activation_checkpointing, largest_batch_elements
    )
    execution = _training_execution(device, provider_name, activation_checkpointing, checkpoint_activations)
    settings = dict(
        **run_settings, portable_resume=portable_resume, backend=backend,
        model_fingerprint=_fingerprint(model), loss_fingerprint=_fingerprint(loss_fn),
        optimizer_fingerprint=_optimizer_fingerprint(optimizer, model),
        portable_v1=portable_v1, portable_v2=portable_v2, portable_v3=portable_v3,
        previous_model_fingerprint=_fingerprint(previous_model, model_class=previous_class),
    )
    experiment_id = _fingerprint(portable_resume)
    output_dir = run_root / experiment_id[:24]
    latest_path, best_path = output_dir / "latest.pt", output_dir / "best.pt"
    saved, source_path = _find_training_checkpoint(
        run_root, output_dir, settings, resume_from, allow_new_trial=allow_new_trial)
    if saved is None and best_path.exists():
        raise FileNotFoundError(f"Missing latest checkpoint in {output_dir}; refusing to overwrite best.pt.")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] experiment {experiment_id[:24]}: {output_dir.resolve()}", flush=True)
    history, validation, loss_history = [], [], []
    diagnostics = {}
    if report_loss_curve is not None:
        # A separate generator fixes the training probe without consuming optimizer samples.
        probe_rng = np.random.default_rng(seed)
        train_probe = [
            make_case(train_pools[n][index], probe_rng, case_id=f"loss-probe-{n}-{index}")
            for n in sizes
            for index in probe_rng.choice(
                len(train_pools[n]), size=min(evaluation_batch_size, len(train_pools[n])),
                replace=False,
            )
        ]
        # Hold the temperature fixed so annealing cannot masquerade as overfitting.
        diagnostics = dict(loss_fn=loss_fn, loss_temperature=temperature_start)
    completed, best_step, best_score, best_state = 0, 0, -1.0, None
    training_seconds = 0.0
    runtime_history = [dict(after_update=0, backend=backend, execution=execution)]

    if saved is not None:
        if not 0 <= saved["step"] <= updates or not 0 <= saved["best_step"] <= saved["step"]:
            raise ValueError("Checkpoint contains invalid training steps.")
        model.load_state_dict(saved["model"])
        # Restore momentum from the checkpoint and keep the destination's kernel implementation.
        kernel_options = [{key: group[key] for key in ("foreach", "fused") if key in group}
                          for group in optimizer.param_groups]
        optimizer.load_state_dict(saved["optimizer"])
        for group, options in zip(optimizer.param_groups, kernel_options):
            for key in ("foreach", "fused"):
                group.pop(key, None)
            group.update(options)
        completed, best_step, best_score = saved["step"], saved["best_step"], saved["best_score"]
        best_state = saved["best_model"]
        history, validation = saved["history"], saved["validation"]
        loss_history = list(saved.get("loss_history", ()))
        training_seconds = saved["training_seconds"]
        rng.bit_generator.state = saved["sampling_rng"]
        previous_backend = saved["settings"]["backend"]
        runtime_history = list(saved.get("runtime_history", [dict(after_update=0, backend=previous_backend)]))
        previous_execution = runtime_history[-1].get("execution", {})
        # Older checkpoints did not record the CUDA device. Restore their RNG state
        # when possible while allowing a different GPU to use its seeded RNG format.
        cuda_changed = device.type == "cuda" and any(
            previous_execution.get(key) != execution.get(key) for key in ("gpu", "cuda")
        )
        backend_changed = previous_backend != backend or cuda_changed
        if backend_changed or previous_execution != execution:
            runtime_history.append(dict(after_update=completed, backend=backend, execution=execution))
        _restore_random_states(saved["random_states"], backend_changed=backend_changed)
        print(f"[{name}] loaded {source_path}", flush=True)
        print(f"[{name}] " + ("training already completed; loading best weights." if completed == updates
                             else f"resuming after update {completed}/{updates}."), flush=True)

    def save():
        _save_checkpoint(latest_path, dict(
            experiment_id=experiment_id, model=_cpu_state(model),
            optimizer=_checkpoint_to_cpu(optimizer.state_dict()),
            step=completed, best_step=best_step, best_score=best_score,
            best_model=best_state, settings=settings, runtime_history=runtime_history,
            history=history, validation=validation, loss_history=loss_history,
            training_seconds=training_seconds,
            sampling_rng=copy.deepcopy(rng.bit_generator.state), random_states=_random_states(),
        ))
        _save_checkpoint(best_path, dict(experiment_id=experiment_id, model=best_state,
                                         step=best_step, score=best_score))
        pd.DataFrame(history).to_csv(output_dir / "training.csv", index=False)
        pd.DataFrame(validation).to_csv(output_dir / "validation.csv", index=False)
        if loss_history and report_loss_curve is not None:
            report_loss_curve(output_dir, history, loss_history)

    def record_loss(validation_loss):
        probe = evaluate_model(
            model, train_probe, device, batch_size=evaluation_batch_size,
            measure_matches=False, **diagnostics,
        )
        loss_history.append(dict(
            step=completed, training_loss=probe.attrs["objective_loss"],
            validation_loss=validation_loss, temperature=temperature_start,
            training_pairs=len(train_probe), validation_pairs=len(validation_cases),
        ))

    def validate():
        nonlocal best_score, best_step, best_state
        state = _random_states()
        try:
            rows = evaluate_model(model, validation_cases, device, name=name,
                                  seed=seed, batch_size=evaluation_batch_size, **diagnostics)
            if diagnostics:
                record_loss(rows.attrs["objective_loss"])
        finally:
            _restore_random_states(state)
        score = validation_score(rows)
        validation.append(dict(step=completed, macro=score,
                               correct=int(rows.correct.sum()), pairs=len(rows)))
        if score > best_score:
            best_score, best_step, best_state = score, completed, _cpu_state(model)
        print(f"[{name}] validation {completed}: macro={score:.4f}; "
              f"best={best_score:.4f} at {best_step}", flush=True)

    (output_dir / "model.txt").write_text(repr(model), encoding="utf-8")
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    needs_loss_point = bool(
        saved is not None and diagnostics and
        (not loss_history or loss_history[-1]["step"] != completed)
    )
    if saved is None:
        validate()
    elif needs_loss_point:
        # Measure the recovered weights at their saved update without altering rankings.
        state = _random_states()
        try:
            rows = evaluate_model(
                model, validation_cases, device, batch_size=evaluation_batch_size,
                measure_matches=False, **diagnostics,
            )
            record_loss(rows.attrs["objective_loss"])
        finally:
            _restore_random_states(state)
    # A transferred checkpoint is copied into the writable workspace before training resumes.
    if saved is None or source_path != latest_path.resolve() or completed == updates or needs_loss_point:
        save()
    return_path = getattr(loss_fn, "requires_path", True)

    def compute_gradients(use_checkpoint):
        A, B, T0 = (batch[key] for key in ("A", "B", "T0"))
        if use_checkpoint is None:
            output = _forward_with_path(model, A, B, T0, return_path=return_path)
        else:
            output = model(A, B, T0, return_path=return_path, checkpoint_activations=use_checkpoint)
        result = loss_fn(output, batch, temperature)
        loss, metrics = result if isinstance(result, tuple) else (result, {})
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise FloatingPointError(f"Loss must be a finite scalar; failed at update {step}.")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True)
        return loss.detach(), metrics, gradient_norm

    for step in range(completed + 1, updates + 1):
        synchronize(device)
        started = time.perf_counter()
        n = sizes[int(rng.integers(len(sizes)))]
        batch_size = max(1, min(batch_max, batch_elements // n**2))
        arrays = sample_training_batch(train_pools[n], batch_size, rng)
        batch = {key: torch.as_tensor(value, dtype=dtype, device=device)
                 for key, value in arrays.items()}
        progress = (step - 1) / max(1, updates - 1)
        temperature = temperature_start + progress * (temperature_end - temperature_start)
        scale = lr_min_fraction + (1 - lr_min_fraction) * 0.5 * (1 + math.cos(math.pi * progress))
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * scale
        model.train()
        optimizer.zero_grad(set_to_none=True)
        retry_cuda_oom = (
            activation_checkpointing == "auto" and device.type == "cuda" and checkpoint_activations is False
        )
        (loss, metrics, gradient_norm), fell_back = _gradients_with_oom_retry(
            compute_gradients, optimizer, checkpoint_activations, retry_cuda_oom
        )
        if fell_back:
            checkpoint_activations = True
            execution = _training_execution(device, provider_name, activation_checkpointing, True)
            runtime_history.append(dict(after_update=completed, backend=backend, execution=execution,
                                        reason="cuda_oom"))
            print(f"[{name}] Update {step} retried with activation checkpointing after CUDA ran out of memory.",
                  flush=True)
        optimizer.step()
        if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all():
            raise FloatingPointError(f"Nonfinite model parameters at update {step}.")
        synchronize(device)
        training_seconds += time.perf_counter() - started
        completed = step
        history.append({"step": step, "n": n, "batch_size": batch_size, "temperature": temperature,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "gradient_norm": float(gradient_norm), "training_seconds": training_seconds,
                        **{key: float(value) for key, value in metrics.items()}, "loss": float(loss)})
        if step == 1 or step % log_every == 0 or step == updates:
            print(f"[{name}] {step}/{updates}: loss={float(loss):.5f}; n={n}; batch={batch_size}", flush=True)
        if step % validate_every == 0 or step == updates:
            validate()
        if step % checkpoint_every == 0 or step % validate_every == 0 or step == updates:
            save()
    model.load_state_dict(best_state)
    model.eval()
    return dict(model=model, name=name, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                best_step=best_step, best_validation=best_score, updates=completed,
                training_seconds=training_seconds, history=pd.DataFrame(history),
                validation=pd.DataFrame(validation), checkpoint=str(best_path),
                experiment_id=experiment_id, run_folder=str(output_dir))

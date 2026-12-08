"""Deterministic clean, edge-flip and shared edge-swap pairs for ablations."""

import hashlib
import operator

import numpy as np

from ..data.graphs import normalize_adjacency
from .noise_benchmark import make_noisy_cases


FLIP_COUNTS = (1, 2, 4, 8)
SWAP_LEVELS = ("1 swap", "2%", "5%", "10%", "20%")
FLIP_SEED = 20261207
SWAP_SEED = 20261203


def _nonnegative_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a nonnegative integer.")
    value = operator.index(value)
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return value


def _flip_cases(cases, count, draw, seed):
    for case in cases:
        raw = case["B_raw"]
        rows, columns = np.triu_indices(len(raw), 1)
        if len(rows) < count:
            continue
        case_id = case["case_id"]
        digest = hashlib.sha256(f"{case_id}|flip:{count}".encode()).digest()
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, draw, int.from_bytes(digest[:8], "little")])
        )
        positions = rng.choice(len(rows), size=count, replace=False)
        left, right = rows[positions], columns[positions]
        removed = int(np.count_nonzero(raw[left, right]))
        noisy = raw.copy()
        noisy[left, right] = noisy[right, left] = 1 - raw[left, right]
        normalized = normalize_adjacency(noisy) if np.any(noisy) else np.zeros_like(case["B"])
        yield dict(case, case_id=f"{case_id}|flip:{count}|{draw}", source_case_id=case_id,
                   B_clean_raw=raw, B_raw=noisy, B=normalized,
                   removed_edges=removed, added_edges=count - removed)


def case_groups(cases, *, flip_draws=3, swap_draws=3, flip_seed=FLIP_SEED,
                swap_seed=SWAP_SEED, include_clean=True):
    """Yield (protocol, level, draw, cases) without keeping all noisy graphs in memory.

    Groups retain the source order. Clean pairs keep their original case IDs.
    Edge flips toggle distinct unordered vertex pairs and omit a graph when
    fewer pairs exist than the requested count. Edge swaps use the main
    benchmark's labels, exclusions, seeds and case IDs. An empty group still
    identifies the requested condition for coverage reporting.
    """
    flip_draws = _nonnegative_integer(flip_draws, "flip_draws")
    swap_draws = _nonnegative_integer(swap_draws, "swap_draws")
    flip_seed = _nonnegative_integer(flip_seed, "flip_seed")
    swap_seed = _nonnegative_integer(swap_seed, "swap_seed")
    cases = tuple(cases)
    if include_clean:
        yield "clean", "clean", 0, [
            dict(case, source_case_id=case["case_id"], B_clean_raw=case["B_raw"],
                 removed_edges=0, added_edges=0)
            for case in cases
        ]
    for count in FLIP_COUNTS:
        for draw in range(flip_draws):
            yield "flip", str(count), draw, list(_flip_cases(cases, count, draw, flip_seed))
    for level in SWAP_LEVELS:
        for draw in range(swap_draws):
            yield "swap", level, draw, make_noisy_cases(cases, level, draw, swap_seed)

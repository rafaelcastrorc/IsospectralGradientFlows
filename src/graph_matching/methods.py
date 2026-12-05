"""The nonlearned methods in the comparison and how each one recovers a permutation.

Every method receives the binary adjacency matrices of one pair and returns a
permutation matrix P with A == P @ B @ P.T when it finds a match. Exact methods
return None only when the graphs are not isomorphic; that answer certifies a
non-isomorphic pair.
"""
from functools import partial
import time
from typing import Callable, NamedTuple

import pandas as pd

from .evaluation import evaluate_solver
from .solvers.anchor_search import spectral_anchor_search_match
from .solvers.exact import bliss_match, nauty_match
from .solvers.klus_sahai import klus_sahai_match
from .solvers.quadratic_assignment import faq_match, grampa_match
from .solvers.spectral import spectral_match, spectral_scores_match


class Method(NamedTuple):
    """A nonlearned matching method; experiment identities hash it as a plain tuple.

    Attributes:
        solve: Function from the binary adjacency matrices (A, B) to a permutation matrix.
        recovery: How the method produces its permutation, recorded in every result row.
        exact: Whether None certifies that the graphs are not isomorphic.
    """

    solve: Callable
    recovery: str
    exact: bool = False


NONLEARNED_METHODS = {
    "spectral": Method(spectral_match, "spectral_hungarian"),
    "nauty": Method(nauty_match, "canonical_label", exact=True),
    "bliss": Method(bliss_match, "canonical_label", exact=True),
    "spectral_scores": Method(spectral_scores_match, "spectral_hungarian"),
    "spectral_anchor_search": Method(spectral_anchor_search_match, "anchor_search"),
    "klus_sahai_32": Method(partial(klus_sahai_match, max_states=32), "marked_vertex_search"),
    "klus_sahai_4096": Method(partial(klus_sahai_match, max_states=4096), "marked_vertex_search"),
    "grampa": Method(grampa_match, "hungarian"),
    "faq_uniform": Method(partial(faq_match, start="uniform"), "faq"),
    "faq_convex": Method(partial(faq_match, start="convex"), "faq"),
    "faq_spectral": Method(partial(faq_match, start="spectral"), "faq"),
}


def evaluate_nonlearned(names, cases, *, seed=0):
    """Evaluate the named nonlearned methods on isomorphic pairs, one pair at a time.

    Args:
        names: Keys of `NONLEARNED_METHODS`.
        cases: Frozen isomorphic pairs.
        seed: Seed recorded in every row.
    """
    unknown = [name for name in names if name not in NONLEARNED_METHODS]
    if unknown:
        raise ValueError(f"Unknown nonlearned methods: {unknown}")
    if not names:
        return pd.DataFrame()
    return pd.concat([
        evaluate_solver(NONLEARNED_METHODS[name].solve, cases, name=name, seed=seed)
        .assign(recovery=NONLEARNED_METHODS[name].recovery)
        for name in names
    ], ignore_index=True)


def certify_non_isomorphic(names, cases):
    """Run exact methods on non-isomorphic pairs and time each certificate.

    Only an exact method can show that two graphs are not isomorphic, so the other
    methods are evaluated on isomorphic pairs alone.

    Args:
        names: Keys of exact methods in `NONLEARNED_METHODS`.
        cases: Frozen pairs whose planted permutation `P` is None.

    Returns:
        One row per method and pair. An exact method that matches a pair labelled
        non-isomorphic raises an error, because the pair set would be wrong.
    """
    rows = []
    for name in names:
        method = NONLEARNED_METHODS[name]
        if not method.exact:
            raise ValueError(f"{name} cannot certify that graphs are not isomorphic.")
        for case in cases:
            if case["P"] is not None:
                raise ValueError(f"Pair {case['case_id']} is isomorphic.")
            started = time.perf_counter()
            permutation = method.solve(case["A_raw"], case["B_raw"])
            seconds = time.perf_counter() - started
            if permutation is not None:
                raise RuntimeError(f"{name} matched pair {case['case_id']}, "
                                   "which the pair set labels non-isomorphic.")
            rows.append(dict(method=name, case_id=case["case_id"], family=case["family"],
                             n=case["n"], certified=True, seconds=seconds))
    return pd.DataFrame(rows)

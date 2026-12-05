"""The methods in the comparison: trained models, fixed flows and nonlearned methods.

Every nonlearned method receives the binary adjacency matrices of one pair and
returns a permutation matrix P with A == P @ B @ P.T when it finds a match. Exact
methods return None only when the graphs are not isomorphic; that answer certifies a
non-isomorphic pair.

The names here key every result row; the labels head the result tables.
"""
from functools import partial
import time
from typing import Callable, NamedTuple

import pandas as pd

from .evaluation import evaluate_solver
from .losses import make_anchor_supervised_loss, reference_flow_loss, reference_score_loss
from .models.flows import ReferenceLearnedFlow, ReferenceScoreNetwork
from .models.spectral_scores import (
    AnchorSupervisedScoreNetwork, SpectralScoreNetwork, network_anchor_search_match,
)
from .solvers.anchor_search import spectral_anchor_search_match
from .solvers.exact import bliss_match, nauty_match
from .solvers.klus_sahai import klus_sahai_match
from .solvers.quadratic_assignment import faq_match, grampa_match
from .solvers.spectral import normalized_spectral_match, spectral_match, spectral_scores_match


class ReferenceModel(NamedTuple):
    """A trained model of the comparison and how to train it again.

    Attributes:
        label: Name in the result tables.
        build: Called as build(seed=seed); returns the freshly initialized model.
        make_loss: Function from the model being trained to its training objective.
        anchor_search: Whether the trained model also scores the anchor search; its
            rows are named "<name>_anchor_search".
    """

    label: str
    build: Callable
    make_loss: Callable
    anchor_search: bool = False


def _same_loss(loss, model):
    """Training objective that does not depend on the model."""
    return loss


REFERENCE_MODELS = {
    "learned_flow": ReferenceModel(
        "Learned flow + recovery",
        partial(ReferenceLearnedFlow, steps=30, flow_width=32, flow_depth=3,
                recovery_width=32, recovery_depth=3, checkpoint_steps=True),
        partial(_same_loss, reference_flow_loss)),
    "score_only": ReferenceModel(
        "Recovery only", partial(ReferenceScoreNetwork, width=32, depth=3),
        partial(_same_loss, reference_score_loss)),
    "spectral_score_network": ReferenceModel(
        "Spectral score network", partial(SpectralScoreNetwork, width=32, depth=3),
        partial(_same_loss, reference_score_loss), anchor_search=True),
    "anchor_supervised_network": ReferenceModel(
        "Anchor-supervised network", partial(AnchorSupervisedScoreNetwork, width=32, depth=3),
        make_anchor_supervised_loss, anchor_search=True),
}


class FixedFlowMethod(NamedTuple):
    """A Cayley flow without trained parameters (`FixedFlow`).

    Attributes:
        label: Name in the result tables.
        steps: Number of Cayley updates.
        step_size: Multiplier on each update.
        penalty: Weight of the nonnegativity direction; 0 is the Brockett flow.
    """

    label: str
    steps: int
    step_size: float
    penalty: float


# The settings that the original validation selected.
FIXED_FLOWS = {
    "fixed_brockett": FixedFlowMethod("Brockett", 30, 0.25, 0.0),
    "fixed_nonnegative": FixedFlowMethod("Nonnegative flow", 30, 0.25, 0.1),
}


class Method(NamedTuple):
    """A nonlearned matching method; experiment identities hash it as a plain tuple.

    Attributes:
        solve: Function from the binary adjacency matrices (A, B) to a permutation matrix.
        label: Name in the result tables.
        recovery: How the method produces its permutation, recorded in every result row.
        exact: Whether None certifies that the graphs are not isomorphic.
        anchor_search: Whether `solve` takes the anchor-search state budget as
            `max_states`.
    """

    solve: Callable
    label: str
    recovery: str
    exact: bool = False
    anchor_search: bool = False


# Klus-Sahai runs with two state budgets: 32, the default budget of the anchor search,
# so both searches can be compared at equal state counts, and 4,096, a resource bound;
# the paper's algorithm has no budget.
NONLEARNED_METHODS = {
    "spectral": Method(spectral_match, "Spectral", "spectral_hungarian"),
    "nauty": Method(nauty_match, "Nauty", "canonical_label", exact=True),
    "bliss": Method(bliss_match, "Bliss", "canonical_label", exact=True),
    "spectral_normalized": Method(normalized_spectral_match, "Spectral, normalized graphs",
                                  "spectral_hungarian"),
    "spectral_scores": Method(spectral_scores_match, "Spectral scores", "spectral_hungarian"),
    "spectral_anchor_search": Method(spectral_anchor_search_match,
                                     "Spectral scores + anchor search", "anchor_search",
                                     anchor_search=True),
    "klus_sahai_32": Method(partial(klus_sahai_match, max_states=32), "Klus–Sahai (32 states)",
                            "marked_vertex_search"),
    "klus_sahai_4096": Method(partial(klus_sahai_match, max_states=4096),
                              "Klus–Sahai (4,096 states)", "marked_vertex_search"),
    "grampa": Method(grampa_match, "GRAMPA", "hungarian"),
    "faq_uniform": Method(partial(faq_match, start="uniform"), "FAQ, uniform start", "faq"),
    "faq_convex": Method(partial(faq_match, start="convex"), "FAQ, convex-relaxation start",
                         "faq"),
    "faq_spectral": Method(partial(faq_match, start="spectral"), "FAQ, spectral start", "faq"),
}


METHOD_NAMES = {
    **{name: model.label for name, model in REFERENCE_MODELS.items()},
    **{f"{name}_anchor_search": f"{model.label} + anchor search"
       for name, model in REFERENCE_MODELS.items() if model.anchor_search},
    **{name: flow.label for name, flow in FIXED_FLOWS.items()},
    **{name: method.label for name, method in NONLEARNED_METHODS.items()},
}


def evaluate_nonlearned(names, cases, *, anchor_states, seed=0):
    """Evaluate the named nonlearned methods on isomorphic pairs, one pair at a time.

    Args:
        names: Keys of `NONLEARNED_METHODS`.
        cases: Frozen isomorphic pairs.
        anchor_states: State budget of every anchor search (`ANCHOR_STATES`).
        seed: Seed recorded in every row.

    Raises:
        RuntimeError: An exact method found no match for a pair whose planted
            permutation verifies, so the method or its library is broken.
    """
    unknown = [name for name in names if name not in NONLEARNED_METHODS]
    if unknown:
        raise ValueError(f"Unknown nonlearned methods: {unknown}")
    if not names:
        return pd.DataFrame()
    frames = []
    for name in names:
        method = NONLEARNED_METHODS[name]
        solve = (partial(method.solve, max_states=anchor_states) if method.anchor_search
                 else method.solve)
        rows = evaluate_solver(solve, cases, name=name, seed=seed).assign(recovery=method.recovery)
        if method.exact and not rows["correct"].all():
            missed = rows.loc[~rows["correct"], "case_id"].tolist()
            raise RuntimeError(f"{name} found no match for isomorphic pairs {missed[:5]}.")
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def evaluate_network_anchor_search(model, cases, *, name, anchor_states, seed=0):
    """Evaluate the anchor search scored by a trained spectral score network.

    Args:
        model: A trained `SpectralScoreNetwork` in evaluation mode.
        cases: Frozen isomorphic pairs.
        name: Name of the trained model; rows are named "<name>_anchor_search".
        anchor_states: State budget of the search (`ANCHOR_STATES`).
        seed: Training seed of the model, recorded in every row.
    """
    return evaluate_solver(
        partial(network_anchor_search_match, model, max_states=anchor_states), cases,
        name=f"{name}_anchor_search", seed=seed, inputs=("A_raw", "B_raw", "T0"),
        parameters=sum(p.numel() for p in model.parameters()), timing="single_pair",
    ).assign(recovery="anchor_search")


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

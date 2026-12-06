"""The methods in the comparison: trained models, fixed flows and nonlearned methods.

Every nonlearned method receives the binary adjacency matrices of one pair and
returns a permutation matrix P with A == P @ B @ P.T when it finds a match. Exact
methods return None only when the graphs are not isomorphic; that answer certifies a
non-isomorphic pair.

The names here key every result row; `METHOD_NAMES` gives the label that heads each
method's result tables.
"""
from functools import partial
import time
from typing import Callable, NamedTuple

import pandas as pd

from .evaluation import evaluate_model_with_recovery, evaluate_solver
from .losses import (
    make_anchor_supervised_loss, reference_flow_loss, reference_score_loss, two_start_loss,
)
from .models.flows import ReferenceLearnedFlow, ReferenceScoreNetwork
from .models.spectral_scores import (
    AnchorSupervisedScoreNetwork, SpectralScoreNetwork, network_anchor_search_match,
)
from .models.spectral_two_start_flow import SpectralTwoStartFlow
from .solvers.anchor_search import spectral_anchor_search_match
from .solvers.exact import bliss_match, nauty_match
from .solvers.klus_sahai import klus_sahai_match
from .solvers.quadratic_assignment import faq_match, grampa_match
from .solvers.spectral import (
    float64_device, normalized_spectral_match, spectral_match, spectral_scores_match,
)


class ReferenceModel(NamedTuple):
    """A trained model of the comparison and how to train it again.

    Attributes:
        build: Called as build(seed=seed); returns the freshly initialized model.
        make_loss: Function from the model being trained to its training objective.
        training: Complete training settings passed to `fit` when the model is retrained.
        anchor_search: Whether the trained model also scores the anchor search; its
            rows are named "<name>_anchor_search".
    """

    build: Callable
    make_loss: Callable
    training: dict
    anchor_search: bool = False


def _same_loss(loss, model):
    """Training objective that does not depend on the model."""
    return loss


# Training settings of every reference model, used when one is trained again. Each round's
# round.json records the settings it was trained with: round 1 of each model trained for
# 20,000 updates, except the spectral two-start learned flow, which trained for 40,000.
REFERENCE_TRAINING_SETTINGS = dict(
    updates=40_000, learning_rate=3e-4, lr_min_fraction=0.05, batch_max=32, batch_elements=32768,
    temperature_start=0.5, temperature_end=0.1, gradient_clip=1.0, validate_every=1000,
    checkpoint_every=250, log_every=50, evaluation_batch_size=16,
)
REFERENCE_MODELS = {
    "learned_flow_with_recovery": ReferenceModel(
        partial(ReferenceLearnedFlow, steps=30, flow_width=32, flow_depth=3,
                recovery_width=32, recovery_depth=3, checkpoint_steps=True),
        partial(_same_loss, reference_flow_loss), REFERENCE_TRAINING_SETTINGS),
    "recovery_network": ReferenceModel(
        partial(ReferenceScoreNetwork, width=32, depth=3),
        partial(_same_loss, reference_score_loss), REFERENCE_TRAINING_SETTINGS),
    "spectral_score_network": ReferenceModel(
        partial(SpectralScoreNetwork, width=32, depth=3),
        partial(_same_loss, reference_score_loss), REFERENCE_TRAINING_SETTINGS, anchor_search=True),
    "anchor_supervised_score_network": ReferenceModel(
        partial(AnchorSupervisedScoreNetwork, width=32, depth=3),
        make_anchor_supervised_loss, REFERENCE_TRAINING_SETTINGS, anchor_search=True),
    "spectral_two_start_learned_flow": ReferenceModel(
        partial(SpectralTwoStartFlow, steps=45, step_size=0.5, width=32, depth=3, anchor_guesses=4),
        partial(_same_loss, two_start_loss), REFERENCE_TRAINING_SETTINGS),
}


class FixedFlowMethod(NamedTuple):
    """A Cayley flow without trained parameters (`FixedFlow`).

    Attributes:
        steps: Number of Cayley steps.
        step_size: Multiplier on each step.
        penalty: Weight of the nonnegativity direction; 0 is the Brockett flow.
    """

    steps: int
    step_size: float
    penalty: float


# The settings selected on the reference validation pairs; `select_fixed_flow` repeats such
# a selection over other step sizes and penalties.
FIXED_FLOWS = {
    "brockett_fixed_flow": FixedFlowMethod(30, 0.25, 0.0),
    "nonnegative_fixed_flow": FixedFlowMethod(30, 0.25, 0.1),
}


class Method(NamedTuple):
    """A nonlearned matching method; experiment identities hash it as a plain tuple.

    Attributes:
        solve: Function from the binary adjacency matrices (A, B) to a permutation matrix.
        recovery: How the method produces its permutation, recorded in every result row.
        exact: Whether None certifies that the graphs are not isomorphic.
        anchor_search: Whether `solve` takes the anchor-search state budget as
            `max_states`.
        on_device: Whether `solve` takes the evaluation device as `device`.
    """

    solve: Callable
    recovery: str
    exact: bool = False
    anchor_search: bool = False
    on_device: bool = False


# Klus-Sahai runs with two state budgets: 32, the default budget of the anchor search,
# so both searches can be compared at equal state counts, and 4,096, a resource bound;
# the paper's algorithm has no budget.
NONLEARNED_METHODS = {
    "spectral": Method(spectral_match, "spectral_hungarian", on_device=True),
    # `spectral` returns None when the spectra differ, as they do for almost every noisy
    # pair (Section 12); this variant returns a permutation for every pair.
    "spectral_any_spectra": Method(partial(spectral_match, compare_spectra=False),
                                   "spectral_hungarian", on_device=True),
    "nauty": Method(nauty_match, "canonical_label", exact=True),
    "bliss": Method(bliss_match, "canonical_label", exact=True),
    "spectral_normalized": Method(normalized_spectral_match, "spectral_hungarian", on_device=True),
    "spectral_scores": Method(spectral_scores_match, "spectral_hungarian", on_device=True),
    "spectral_anchor_search": Method(spectral_anchor_search_match, "anchor_search",
                                     anchor_search=True, on_device=True),
    "klus_sahai_32": Method(partial(klus_sahai_match, max_states=32), "marked_vertex_search"),
    "klus_sahai_4096": Method(partial(klus_sahai_match, max_states=4096),
                              "marked_vertex_search"),
    "grampa": Method(grampa_match, "hungarian"),
    "faq_uniform": Method(partial(faq_match, start="uniform"), "faq"),
    "faq_10_starts": Method(partial(faq_match, start="uniform", random_starts=9), "faq"),
    "faq_convex": Method(partial(faq_match, start="convex"), "faq"),
    "faq_spectral": Method(partial(faq_match, start="spectral"), "faq", on_device=True),
}


# Table labels are kept apart from the definitions above: a saved comparison is named by
# the fingerprint of the code that produced it, and renaming a label must not discard it.
_LABELS = {
    "learned_flow_with_recovery": "Learned flow + recovery network",
    "recovery_network": "Recovery network (no flow)",
    "spectral_score_network": "Spectral score network (no flow)",
    "anchor_supervised_score_network": "Anchor-supervised score network (no flow)",
    "spectral_two_start_learned_flow": "Spectral learned flow, two starts",
    "brockett_fixed_flow": "Brockett flow (fixed)",
    "nonnegative_fixed_flow": "Nonnegative flow (fixed)",
    "spectral": "Spectral",
    "spectral_any_spectra": "Spectral, spectra not compared",
    "nauty": "Nauty",
    "bliss": "Bliss",
    "spectral_normalized": "Spectral, normalized graphs",
    "spectral_scores": "Spectral scores",
    "spectral_anchor_search": "Spectral scores + anchor search",
    "klus_sahai_32": "Klus–Sahai (32 states)",
    "klus_sahai_4096": "Klus–Sahai (4,096 states)",
    "grampa": "GRAMPA",
    "faq_uniform": "FAQ, uniform start",
    "faq_10_starts": "FAQ, uniform start and 9 random starts",
    "faq_convex": "FAQ, convex-relaxation start",
    "faq_spectral": "FAQ, spectral start",
}
_mismatched = {*REFERENCE_MODELS, *FIXED_FLOWS, *NONLEARNED_METHODS} ^ set(_LABELS)
if _mismatched:
    raise RuntimeError(f"Every method needs exactly one table label: {sorted(_mismatched)}")

METHOD_NAMES = {
    **{name: _LABELS[name] for name in REFERENCE_MODELS},
    **{f"{name}_anchor_search": f"{_LABELS[name]} + anchor search"
       for name, model in REFERENCE_MODELS.items() if model.anchor_search},
    **{name: _LABELS[name] for name in (*FIXED_FLOWS, *NONLEARNED_METHODS)},
}


def evaluate_nonlearned(names, cases, *, anchor_states, device="cpu", seed=0):
    """Evaluate the named nonlearned methods, one pair at a time.

    Args:
        names: Keys of `NONLEARNED_METHODS`.
        cases: Frozen isomorphic pairs, or noisy copies of them.
        anchor_states: State budget of every anchor search (`ANCHOR_STATES`).
        device: Evaluation device, passed to the methods with `on_device`.
        seed: Seed recorded in every row.

    Raises:
        RuntimeError: An exact method found no match for a pair whose planted
            permutation maps A onto the observed B, so the method or its library is broken.
    """
    unknown = [name for name in names if name not in NONLEARNED_METHODS]
    if unknown:
        raise ValueError(f"Unknown nonlearned methods: {unknown}")
    if not names:
        return pd.DataFrame()
    frames = []
    for name in names:
        method = NONLEARNED_METHODS[name]
        solve = method.solve
        if method.anchor_search:
            solve = partial(solve, max_states=anchor_states)
        if method.on_device:
            solve = partial(solve, device=device)
        timing = f"single_pair_{float64_device(device).type}" if method.on_device else "single_pair_cpu"
        rows = evaluate_solver(solve, cases, name=name, seed=seed, timing=timing).assign(
            recovery=method.recovery)
        # Check exact methods on the pairs the planted permutation still maps A onto. A noisy
        # copy isomorphic to A only under another permutation is not checked.
        missed = rows["planted_mismatched_edges"].eq(0) & rows["mismatched_edges"].ne(0)
        if method.exact and missed.any():
            raise RuntimeError(f"{name} found no match for isomorphic pairs "
                               f"{rows.loc[missed, 'case_id'].tolist()[:5]}.")
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def evaluate_network_anchor_search(model, cases, *, name, anchor_states, seed=0):
    """Evaluate the anchor search scored by a trained spectral score network.

    Args:
        model: A trained `SpectralScoreNetwork` in evaluation mode.
        cases: Frozen isomorphic pairs, or noisy copies of them.
        name: Name of the trained model; rows are named "<name>_anchor_search".
        anchor_states: State budget of the search (`ANCHOR_STATES`).
        seed: Training seed of the model, recorded in every row.
    """
    return evaluate_solver(
        partial(network_anchor_search_match, model, max_states=anchor_states), cases,
        name=f"{name}_anchor_search", seed=seed, inputs=("A_raw", "B_raw", "T0"),
        parameters=sum(p.numel() for p in model.parameters()),
        timing=f"single_pair_{next(model.parameters()).device.type}",
    ).assign(recovery="anchor_search")


def anchor_search_networks(names):
    """The named trained models that also score the anchor search."""
    return [name for name in names
            if name in REFERENCE_MODELS and REFERENCE_MODELS[name].anchor_search]


def evaluate_baselines(models, names, cases, *, device, seed, anchor_states, settings):
    """Evaluate every baseline of a comparison on frozen isomorphic pairs or their noisy copies.

    Args:
        models: Loaded reference models and fixed flows, keyed by their names.
        names: Keys of the nonlearned methods to evaluate (`BASELINE_METHODS`).
        cases: Frozen isomorphic pairs, or noisy copies of them.
        device: Device the models run on.
        seed: Seed of the reference checkpoints, recorded in every row.
        anchor_states: State budget of every anchor search (`ANCHOR_STATES`).
        settings: Keyword settings of `evaluate_model_with_recovery`: recovery rule,
            Sinkhorn temperature and iterations, and batch size.
    """
    return pd.concat([
        *[evaluate_model_with_recovery(model, cases, device, name=name, seed=seed, **settings)
          for name, model in models.items()],
        evaluate_nonlearned(names, cases, anchor_states=anchor_states, device=device, seed=seed),
        *[evaluate_network_anchor_search(models[name], cases, name=name,
                                         anchor_states=anchor_states, seed=seed)
          for name in anchor_search_networks(models)],
    ], ignore_index=True)


def certify_baselines(names, cases):
    """Certify non-isomorphic pairs with the exact methods among `names`.

    Args:
        names: Keys of the nonlearned methods in the comparison (`BASELINE_METHODS`).
        cases: Frozen pairs whose planted permutation `P` is None.

    Returns:
        The rows of `certify_non_isomorphic`, or None when there are no such pairs or no
        exact method among `names`.
    """
    exact = [name for name in names if NONLEARNED_METHODS[name].exact]
    if not cases or not exact:
        return None
    return certify_non_isomorphic(exact, cases)


def certify_non_isomorphic(names, cases):
    """Run exact methods on non-isomorphic pairs and time each certificate.

    Only an exact method can show that two graphs are not isomorphic, so the other
    methods are evaluated on isomorphic pairs alone.

    Args:
        names: Keys of exact methods in `NONLEARNED_METHODS`.
        cases: Frozen pairs whose planted permutation `P` is None.

    Returns:
        One row per method and pair. An exact method that matches a pair labeled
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

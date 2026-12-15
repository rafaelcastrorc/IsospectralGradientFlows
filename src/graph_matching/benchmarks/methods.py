"""The methods in the comparison: trained models, fixed flows and nonlearned methods.

Every nonlearned method receives the binary adjacency matrices of one pair and
returns a permutation matrix P with A == P @ B @ P.T when it finds a match. Exact
methods return None only when the graphs are not isomorphic; that answer certifies a
non-isomorphic pair.

The names here key every result row; `METHOD_NAMES` gives the label that heads each
method's result tables.
"""
from functools import partial
import inspect
import time
from typing import Callable, NamedTuple, Optional

import pandas as pd
import torch

from .evaluation import evaluate_model_with_recovery, evaluate_solver
from .noise_benchmark import evaluate_model_starts
from ..identity import _fingerprint
from ..models.assignment_flow import AssignmentFlow
from ..models.individualizing_coset_flow import IndividualizingCosetFlow, individualization_search
from ..data.permutations import permutation_matrix
from ..models.coset_projected_flow import CosetProjectedFlow, make_coset_flow_loss
from ..models.proximal_coset_flow import ProximalCosetFlow, make_proximal_flow_loss
from ..models.robust_cayley import RobustCayleyFlow
from ..models.decoding import DecodingModel
from ..models.double_bracket_flow_matching import (
    DoubleBracketFlowMatching, make_flow_matching_loss,
)
from ..training.losses import (
    chained_fgnn_loss, dgmc_loss, make_anchor_flow_loss, make_anchor_supervised_loss, permutation_loss,
    reference_flow_loss, reference_score_loss, tgae_loss, two_start_loss,
)
from ..models.anchor_flow import AnchorFlow
from ..models.chained_fgnn import ChainedFGNN
from ..models.dgmc import DeepGraphMatchingConsensus
from ..models.flows import ReferenceLearnedFlow, ReferenceScoreNetwork
from ..models.pair_fitted import GADL, SIGMA
from ..models.pca_gm import PCAGM
from ..models.spectral_scores import (
    AnchorSupervisedScoreNetwork, SpectralScoreNetwork, network_anchor_search_match,
)
from ..models.schrodinger_bridge import SchrodingerBridge, make_bridge_loss
from ..models.spectral_two_start_flow import SpectralTwoStartFlow
from ..models.tgae import TGAE
from ..solvers.anchor_search import spectral_anchor_guess_match, spectral_anchor_search_match
from ..solvers.exact import bliss_match, nauty_match
from ..solvers.fugal import fugal_match
from ..solvers.gromov_wasserstein import bapg_match
from ..solvers.cone_align import cone_match
from ..solvers.klus_sahai import klus_sahai_match
from ..solvers.network_alignment import (degree_profile_match, final_match, isorank_match,
                                          qpds_match)
from ..solvers.proximal_ir import pir_match
from ..solvers.quadratic_assignment import faq_match, grampa_match
from ..solvers.scalable_gw import sgwl_match
from ..solvers.seeded_graph_matching import sgm_match
from ..solvers.spectral import normalized_spectral_match, spectral_match, spectral_scores_match


class ReferenceModel(NamedTuple):
    """A trained model of the comparison and how to train it again.

    Attributes:
        build: Called as build(seed=seed); returns the freshly initialized model.
        make_loss: Function from the model being trained to its training objective.
        training: Complete training settings passed to `fit` when the model is retrained.
        anchor_search: Whether the trained model also scores the anchor search; its
            rows are named "<name>_anchor_search".
        flow: Whether the model is a learned flow, which moves a matrix through steps;
            the tables group it with the learned flows.
        noise_benchmarks: Whether the noise, larger-graph and starting-matrix benchmarks
            evaluate the model and its variants.
        variants: Other methods built from the same trained weights, keyed by the suffix
            of their names ("<name>_<suffix>"), each with the keyword arguments `build`
            takes for it.
        make_optimizer: Function from (parameters, lr) to the optimizer `train_round` gives
            `fit`, with lr the model's learning rate. None uses Adam.
    """

    build: Callable
    make_loss: Callable
    training: dict
    anchor_search: bool = False
    flow: bool = False
    noise_benchmarks: bool = True
    variants: dict = {}
    make_optimizer: Optional[Callable] = None


def _same_loss(loss, model):
    """Training objective that does not depend on the model."""
    return loss


# Training settings of every reference model.
REFERENCE_TRAINING_SETTINGS = dict(
    updates=40_000, learning_rate=3e-4, lr_min_fraction=0.05, batch_max=32, batch_elements=32768,
    temperature_start=0.5, temperature_end=0.1, gradient_clip=1.0, validate_every=1000,
    checkpoint_every=250, log_every=50, evaluation_batch_size=16,
)
# A gradient norm no update reaches; `fit` needs a positive number.
UNCLIPPED = 1e12
REFERENCE_MODELS = {
    "learned_flow_with_recovery": ReferenceModel(
        partial(ReferenceLearnedFlow, steps=30, flow_width=32, flow_depth=3,
                recovery_width=32, recovery_depth=3, checkpoint_steps=True),
        partial(_same_loss, reference_flow_loss), REFERENCE_TRAINING_SETTINGS, flow=True),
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
        partial(_same_loss, two_start_loss), REFERENCE_TRAINING_SETTINGS, flow=True),
    # The steps, network size and anchor guesses of the spectral two-start learned flow, so
    # the two models differ in their generator, step size and training objective only.
    "double_bracket_flow_matching": ReferenceModel(
        partial(DoubleBracketFlowMatching, steps=45, width=32, depth=3, anchor_guesses=4),
        make_flow_matching_loss, REFERENCE_TRAINING_SETTINGS, flow=True),
    # Validation selects the weights with the 50-step bridge and Hungarian decoding; the
    # variants run the same weights with one step, or refine the scores with FAQ. The noise
    # and starting-matrix benchmarks leave the bridge out: its 50 steps on their graphs of
    # up to 256 vertices would take about 60 hours on one GPU (README).
    "schrodinger_bridge": ReferenceModel(
        partial(SchrodingerBridge, steps=50), make_bridge_loss, REFERENCE_TRAINING_SETTINGS,
        flow=True, noise_benchmarks=False, variants={"1_step": dict(steps=1), "faq": dict(faq=True),
                  "1_step_faq": dict(steps=1, faq=True)}),
    # The anchor-supervised score network with a flow in front of it that starts from the
    # anchors. The second model does not hold the anchors during the flow.
    "anchor_flow": ReferenceModel(
        partial(AnchorFlow, steps=5, width=32, depth=3), make_anchor_flow_loss,
        REFERENCE_TRAINING_SETTINGS, anchor_search=True, flow=True),
    "anchor_flow_released": ReferenceModel(
        partial(AnchorFlow, steps=5, width=32, depth=3, hold_anchors=False),
        make_anchor_flow_loss, REFERENCE_TRAINING_SETTINGS, anchor_search=True, flow=True),
    # Published matching networks, with their authors' optimizers: DGMC uses Adam at a
    # constant rate without gradient clipping, and PCA-GM SGD with Nesterov momentum. PCA-GM
    # keeps this project's clipping: without it, training diverges within 200 updates.
    "dgmc": ReferenceModel(
        DeepGraphMatchingConsensus, partial(_same_loss, dgmc_loss),
        {**REFERENCE_TRAINING_SETTINGS, "learning_rate": 1e-3, "lr_min_fraction": 1.0,
         "gradient_clip": UNCLIPPED}),
    "pca_gm": ReferenceModel(
        PCAGM, partial(_same_loss, permutation_loss),
        {**REFERENCE_TRAINING_SETTINGS, "learning_rate": 2e-3},
        make_optimizer=partial(torch.optim.SGD, momentum=0.9, nesterov=True)),
    # Chained FGNNs: ten links trained one after another (`train_round` runs one stage per
    # link), 4,000 updates each, so the chain has the same 40,000 updates as every model.
    # The authors' Adam at 1e-4 without gradient clipping; their learning rate falls on
    # plateaus to at least 5e-6, here along the cosine to the same 5e-6 in every stage.
    "chfgnn": ReferenceModel(
        ChainedFGNN, partial(_same_loss, chained_fgnn_loss),
        {**REFERENCE_TRAINING_SETTINGS, "updates": 4000, "learning_rate": 1e-4,
         "lr_min_fraction": 0.05, "gradient_clip": UNCLIPPED},
        variants={"faq": dict(faq=True)}),
    # T-GAE: the authors' Adam at 1e-3 with weight decay 5e-4, a constant learning rate and
    # no gradient clipping. Its autoencoder loss does not read the planted permutation.
    "tgae": ReferenceModel(
        TGAE, partial(_same_loss, tgae_loss),
        {**REFERENCE_TRAINING_SETTINGS, "learning_rate": 1e-3, "lr_min_fraction": 1.0,
         "gradient_clip": UNCLIPPED},
        make_optimizer=partial(torch.optim.Adam, weight_decay=5e-4)),
}


# These rounds use shorter training schedules and different validation criteria.
# Load them separately so the original 40,000-update reference protocol stays fixed.
_CAYLEY_SETTINGS = dict(REFERENCE_TRAINING_SETTINGS, updates=5000, learning_rate=1e-4,
                        batch_max=16, batch_elements=16384, log_every=100)
_COSET_SETTINGS = dict(REFERENCE_TRAINING_SETTINGS, updates=2000, validate_every=500)
TRIAL_MODELS = {
    "robust_cayley_flow": ReferenceModel(
        RobustCayleyFlow, partial(_same_loss, two_start_loss), _CAYLEY_SETTINGS, flow=True),
    "quadratic_cayley_flow": ReferenceModel(
        partial(RobustCayleyFlow, cutoff=None), partial(_same_loss, two_start_loss),
        _CAYLEY_SETTINGS, flow=True),
    "assignment_flow": ReferenceModel(
        AssignmentFlow, partial(_same_loss, reference_score_loss),
        dict(_CAYLEY_SETTINGS, learning_rate=1e-3), flow=True),
    "coset_projected_flow": ReferenceModel(
        partial(CosetProjectedFlow, train_flow=False), make_coset_flow_loss,
        _COSET_SETTINGS, flow=True, noise_benchmarks=False),
    "proximal_coset_flow": ReferenceModel(
        partial(ProximalCosetFlow, train_flow=False), make_proximal_flow_loss,
        _COSET_SETTINGS, flow=True),
}


TRAINED_MODELS = {**REFERENCE_MODELS, **TRIAL_MODELS}


def add_individualizing_decoder(models, checkpoints):
    """Reuse the selected coset round, including when a later round is loaded."""
    parent = "coset_projected_flow"
    if parent in models:
        model = IndividualizingCosetFlow(train_flow=False)
        model.load_state_dict(models[parent].state_dict())
        device = next(models[parent].parameters()).device
        models["individualizing_coset_flow"] = model.to(device).eval().requires_grad_(False)
        checkpoints["individualizing_coset_flow"] = checkpoints[parent]


def search_only(A, B):
    """Return the first verified permutation within the same 256-state search budget."""
    indices, _ = individualization_search(A, B, max_states=256)
    return None if indices is None else permutation_matrix(indices)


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


# Unsupervised networks fitted to each pair by their forward pass (`models/pair_fitted.py`);
# they have no weights to train beforehand. GADL's configuration is the better of the
# authors' two on the first noisy copy of the reference validation pairs at every noise
# level of Section 12 (mean macro accuracy 13.5% with the Douban settings, 10.8% with the
# ACM-DBLP settings).
PAIR_FITTED_MODELS = {
    "sigma": partial(SIGMA, seed=0),
    "gadl": partial(GADL, seed=0, configuration="douban"),
}


class Method(NamedTuple):
    """A nonlearned matching method; experiment identities hash it as a plain tuple.

    Attributes:
        solve: Function from the binary adjacency matrices (A, B) to a permutation matrix.
        recovery: How the method produces its permutation, recorded in every result row.
        exact: Whether None certifies that the graphs are not isomorphic.
        anchor_search: Whether `solve` takes the anchor-search state budget as
            `max_states`.
    """

    solve: Callable
    recovery: str
    exact: bool = False
    anchor_search: bool = False


# Klus-Sahai runs with two state budgets: 32, the default budget of the anchor search,
# so both searches can be compared at equal state counts, and 4,096, a resource bound;
# the paper's algorithm has no budget.
NONLEARNED_METHODS = {
    "individualization_only": Method(search_only, "individualization_search"),
    "spectral": Method(spectral_match, "spectral_hungarian"),
    # `spectral` returns None when the spectra differ, as they do for almost every noisy
    # pair (Section 12); this variant returns a permutation for every pair.
    "spectral_any_spectra": Method(partial(spectral_match, compare_spectra=False),
                                   "spectral_hungarian"),
    "nauty": Method(nauty_match, "canonical_label", exact=True),
    "bliss": Method(bliss_match, "canonical_label", exact=True),
    "spectral_normalized": Method(normalized_spectral_match, "spectral_hungarian"),
    "spectral_scores": Method(spectral_scores_match, "spectral_hungarian"),
    "spectral_anchor_search": Method(spectral_anchor_search_match, "anchor_search",
                                     anchor_search=True),
    # Four guesses, as in the spectral two-start learned flow.
    "spectral_anchor_guesses": Method(partial(spectral_anchor_guess_match, guesses=4),
                                      "color_classes_anchor_guesses"),
    "klus_sahai_32": Method(partial(klus_sahai_match, max_states=32), "marked_vertex_search"),
    "klus_sahai_4096": Method(partial(klus_sahai_match, max_states=4096),
                              "marked_vertex_search"),
    "grampa": Method(grampa_match, "hungarian"),
    "faq_uniform": Method(partial(faq_match, start="uniform"), "faq"),
    "faq_10_starts": Method(partial(faq_match, start="uniform", random_starts=9), "faq"),
    "faq_convex": Method(partial(faq_match, start="convex"), "faq"),
    "faq_spectral": Method(partial(faq_match, start="spectral"), "faq"),
    # The authors' MATLAB code of FAQ from the convex start; `faq_convex` uses another
    # port of the convex relaxation and SciPy's FAQ.
    "sgm_convex": Method(sgm_match, "faq"),
    # Gromov-Wasserstein graph matching with the paper's settings, which were not tuned.
    "bapg_gw": Method(bapg_match, "bapg_hungarian"),
    # The feature weight is the best of the paper's values (0.1, 0.5, 1, 2) on the reference
    # validation pairs: on clean pairs all four score the same, so the choice uses their
    # first noisy copy at every noise level of Section 12 (mean macro accuracy 42.9% at 0.5;
    # 42.3%, 42.0% and 39.9% at 0.1, 1 and 2).
    "fugal": Method(partial(fugal_match, mu=0.5), "fugal_hungarian"),
    # The network-alignment baselines of the noisy-matching literature, with the settings
    # of Skitsas et al.'s comparison (`solvers/network_alignment.py`, `cone_align.py`).
    "qpds": Method(qpds_match, "hungarian"),
    "isorank": Method(isorank_match, "hungarian"),
    "final": Method(final_match, "hungarian"),
    "degree_profile": Method(degree_profile_match, "hungarian"),
    "cone_align": Method(cone_match, "hungarian"),
    # The entropic step beta is the best of 0.025, 0.05, 0.1 and 0.2 (the authors' value and
    # Skitsas et al.'s are the ends) on the first noisy copy of the reference validation pairs
    # at every noise level of Section 12: mean macro accuracy 26.0% at 0.025; 24.9%, 23.2% and
    # 18.9% at 0.05, 0.1 and 0.2.
    "sgwl": Method(partial(sgwl_match, beta=0.025), "sgwl_greedy"),
    "pir": Method(pir_match, "proximal_individualization_refinement"),
}


# Table labels are kept apart from the definitions above: a saved comparison is named by
# the fingerprint of the code that produced it, and renaming a label must not discard it.
TRIAL_NAMES = {
    "robust_cayley_flow": "Robust Cayley Flow",
    "assignment_flow": "Assignment Flow",
    "assignment_support": "Assignment Flow, support only",
    "quadratic_cayley_flow": "Cayley Flow, quadratic control",
    "proximal_coset_flow": "Proximal Coset Flow",
    "coset_projected_flow": "Coset Projected",
    "individualizing_coset_flow": "Individualizing Coset, 256 states",
    "individualization_only": "Search alone, 256 states",
}

_LABELS = {
    **TRIAL_NAMES,
    "learned_flow_with_recovery": "Learned flow + recovery network",
    "recovery_network": "Recovery network (no flow)",
    "spectral_score_network": "Spectral score network (no flow)",
    "anchor_supervised_score_network": "Anchor-supervised score network (no flow)",
    "spectral_two_start_learned_flow": "Spectral learned flow, two starts",
    "double_bracket_flow_matching": "Double-bracket flow matching, two starts",
    "schrodinger_bridge": "Schrödinger bridge (50 steps)",
    "schrodinger_bridge_1_step": "Schrödinger bridge (1 step)",
    "schrodinger_bridge_faq": "Schrödinger bridge (50 steps) + FAQ",
    "schrodinger_bridge_1_step_faq": "Schrödinger bridge (1 step) + FAQ",
    "anchor_flow": "Anchor flow, anchors held",
    "anchor_flow_released": "Anchor flow, anchors not held",
    "dgmc": "DGMC (no flow)",
    "pca_gm": "PCA-GM (no flow)",
    "chfgnn": "Chained FGNNs (ChFGNN)",
    "chfgnn_faq": "Chained FGNNs (ChFGNN) + FAQ",
    "tgae": "T-GAE (no flow)",
    "sigma": "SIGMA (fitted to each pair)",
    "gadl": "GADL (fitted to each pair)",
    "brockett_fixed_flow": "Brockett flow (fixed)",
    "nonnegative_fixed_flow": "Nonnegative flow (fixed)",
    "spectral": "Spectral",
    "spectral_any_spectra": "Spectral, spectra not compared",
    "nauty": "Nauty",
    "bliss": "Bliss",
    "spectral_normalized": "Spectral, normalized graphs",
    "spectral_scores": "Spectral scores",
    "spectral_anchor_search": "Spectral scores + anchor search",
    "spectral_anchor_guesses": "Spectral scores + 4 anchor guesses",
    "klus_sahai_32": "Klus–Sahai (32 states)",
    "klus_sahai_4096": "Klus–Sahai (4,096 states)",
    "grampa": "GRAMPA",
    "faq_uniform": "FAQ, uniform start",
    "faq_10_starts": "FAQ, uniform start and 9 random starts",
    "faq_convex": "FAQ, convex-relaxation start",
    "faq_spectral": "FAQ, spectral start",
    "sgm_convex": "FAQ, convex-relaxation start (authors' code)",
    "bapg_gw": "BAPG Gromov–Wasserstein",
    "fugal": "FUGAL",
    "qpds": "QP-DS (convex relaxation + Hungarian)",
    "isorank": "IsoRank",
    "final": "FINAL",
    "degree_profile": "DegreeProfile",
    "cone_align": "CONE-Align",
    "sgwl": "S-GWL",
    "pir": "Proximal individualization-refinement (PIR)",
}
REFERENCE_VARIANTS = {f"{name}_{suffix}": name for name, model in REFERENCE_MODELS.items()
                      for suffix in model.variants}
_mismatched = ({*TRAINED_MODELS, "individualizing_coset_flow", "assignment_support",
                *REFERENCE_VARIANTS, *FIXED_FLOWS, *PAIR_FITTED_MODELS, *NONLEARNED_METHODS}
               ^ set(_LABELS))
if _mismatched:
    raise RuntimeError(f"Every method needs exactly one table label: {sorted(_mismatched)}")

METHOD_NAMES = {
    **{name: _LABELS[name] for name in REFERENCE_MODELS},
    **{name: _LABELS[name] for name in REFERENCE_VARIANTS},
    **{f"{name}_anchor_search": f"{_LABELS[name]} + anchor search"
       for name, model in REFERENCE_MODELS.items() if model.anchor_search},
    **{name: _LABELS[name] for name in (*FIXED_FLOWS, *PAIR_FITTED_MODELS, *NONLEARNED_METHODS)
       if name not in TRIAL_NAMES},
    **dict(sorted(TRIAL_NAMES.items())),
}


def evaluate_nonlearned_method(name, method, cases, *, anchor_states, seed=0):
    """Evaluate one nonlearned method, with pairs solved in parallel worker processes.

    Args:
        name: Key of the method in `NONLEARNED_METHODS`, recorded in every row.
        method: The method, `NONLEARNED_METHODS[name]`.
        cases: Frozen isomorphic pairs, or noisy copies of them.
        anchor_states: State budget of an anchor search (`ANCHOR_STATES`); other methods
            ignore it.
        seed: Seed recorded in every row.

    Raises:
        RuntimeError: An exact method found no match for a pair whose planted
            permutation maps A onto the observed B, so the method or its library is broken.
    """
    solve = method.solve
    if method.anchor_search:
        solve = partial(solve, max_states=anchor_states)
    rows = evaluate_solver(solve, cases, name=name, seed=seed, timing="single_pair_cpu",
                           processes=-1).assign(recovery=method.recovery)
    # Check exact methods on the pairs the planted permutation still maps A onto. A noisy
    # copy isomorphic to A only under another permutation is not checked.
    missed = rows["planted_mismatched_edges"].eq(0) & rows["mismatched_edges"].ne(0)
    if method.exact and missed.any():
        raise RuntimeError(f"{name} found no match for isomorphic pairs "
                           f"{rows.loc[missed, 'case_id'].tolist()[:5]}.")
    return rows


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


class BaselineEvaluation(NamedTuple):
    """One baseline method of a comparison, with what its result rows depend on.

    Attributes:
        name: Method name recorded in its rows.
        identity: Everything besides the pairs that can change the method's rows, part by
            part: "code" (portable fingerprint of the function that produces the rows),
            "model" (fingerprint of a model's code, configuration and weights; absent for
            nonlearned methods), "settings" (only the evaluation settings the method reads)
            and "seed".
        evaluate: Function from pairs to the method's rows.
        certify: For an exact method, function from non-isomorphic pairs to its
            certificate rows; None otherwise.
    """

    name: str
    identity: dict
    evaluate: Callable
    certify: Optional[Callable] = None


def _code(*objects):
    """Portable fingerprint of code that names library objects by their public paths, so
    results stored on one machine are recognized on another with other library versions."""
    return _fingerprint(*objects, portable=True, public_library_paths=True)


# The evaluation settings of `evaluate_model_with_recovery`.
_RECOVERY_SETTINGS = ("recovery_method", "batch_size", "sinkhorn_temperature",
                      "sinkhorn_iterations")


def _model_settings(model, settings):
    """The evaluation settings that `evaluate_model_with_recovery` reads for this model, with
    the defaults of those not given."""
    defaults = {key: parameter.default for key, parameter
                in inspect.signature(evaluate_model_with_recovery).parameters.items()
                if key in _RECOVERY_SETTINGS}
    settings = {**defaults, **settings}
    if isinstance(model, DecodingModel):
        keys = ("batch_size",)
    elif settings["recovery_method"] == "sinkhorn":
        keys = _RECOVERY_SETTINGS
    else:
        keys = ("recovery_method", "batch_size")
    return {key: settings[key] for key in keys}


def baseline_evaluations(models, names, *, device, seed, anchor_states, settings, starts=None,
                         noise=False):
    """Every baseline method of a comparison, each with the identity of its own rows.

    A method's identity covers only its own code, model and the settings it reads, so
    adding, changing or retraining one method leaves the identity of every other one
    unchanged.

    Args:
        models: Loaded reference models and fixed flows, keyed by their names.
        names: Keys of the nonlearned methods to evaluate (`BASELINE_METHODS`).
        device: Device the models run on.
        seed: Seed of the reference checkpoints, recorded in every row.
        anchor_states: State budget of every anchor search (`ANCHOR_STATES`).
        settings: Keyword settings of `evaluate_model_with_recovery`: recovery rule,
            Sinkhorn temperature and iterations, and batch size.
        starts: For the starting-matrix benchmark, the number of starts per pair; it
            evaluates only the models, with `evaluate_model_starts`. None evaluates every
            baseline once per pair.
        noise: Whether the comparison is a noise or starting-matrix benchmark, which
            leaves out the reference models without `noise_benchmarks` and their variants.
    """
    unknown = [name for name in names if name not in NONLEARNED_METHODS]
    if unknown:
        raise ValueError(f"Unknown nonlearned methods: {unknown}")
    evaluations = []
    for name, model in models.items():
        entry = TRAINED_MODELS.get(REFERENCE_VARIANTS.get(name, name))
        # Only the three shorter flows have a ten-start benchmark.
        if starts is not None and name in ("proximal_coset_flow", "assignment_support"):
            continue
        if (noise or starts is not None) and name == "individualizing_coset_flow":
            continue
        if (noise or starts is not None) and entry is not None and not entry.noise_benchmarks:
            continue
        identity = dict(model=_code(model), settings=_model_settings(model, settings), seed=seed)
        if starts is None:
            identity["code"] = _code(evaluate_model_with_recovery)
            evaluate = partial(evaluate_model_with_recovery, model, device=device, name=name,
                               seed=seed, **settings)
        else:
            identity.update(code=_code(evaluate_model_starts), starts=starts)
            evaluate = partial(evaluate_model_starts, model, device=device, name=name, seed=seed,
                               starts=starts, **settings)
        evaluations.append(BaselineEvaluation(name, identity, evaluate))
    if starts is not None:
        return evaluations
    for name in names:
        if noise and name == "individualization_only":
            continue
        method = NONLEARNED_METHODS[name]
        method_settings = dict(anchor_states=anchor_states) if method.anchor_search else {}
        # An exact method's record also covers its certificates on non-isomorphic pairs.
        producers = (evaluate_nonlearned_method, certify_method) if method.exact else (
            evaluate_nonlearned_method,)
        identity = dict(code=_code(*producers, method), settings=method_settings, seed=seed)
        evaluate = partial(evaluate_nonlearned_method, name, method, anchor_states=anchor_states,
                           seed=seed)
        certify = partial(certify_method, name, method) if method.exact else None
        evaluations.append(BaselineEvaluation(name, identity, evaluate, certify))
    for name in anchor_search_networks(models):
        identity = dict(code=_code(evaluate_network_anchor_search), model=_code(models[name]),
                        settings=dict(anchor_states=anchor_states), seed=seed)
        evaluate = partial(evaluate_network_anchor_search, models[name], name=name,
                           anchor_states=anchor_states, seed=seed)
        evaluations.append(BaselineEvaluation(f"{name}_anchor_search", identity, evaluate))
    return evaluations


def evaluate_baselines(evaluations, cases, non_isomorphic=()):
    """Rows of baseline methods on isomorphic pairs, and the exact methods' certificates.

    Args:
        evaluations: Methods from `baseline_evaluations`.
        cases: Frozen isomorphic pairs, or noisy copies of them.
        non_isomorphic: Frozen pairs whose planted permutation `P` is None. Only exact
            methods can show that two graphs are not isomorphic, so the other methods are
            evaluated on isomorphic pairs alone.

    Returns:
        The rows of every method in the order given, and the certificate rows of the exact
        methods, or None when there are no non-isomorphic pairs or no exact method.
    """
    if not evaluations:
        return pd.DataFrame(), None
    rows = pd.concat([evaluation.evaluate(cases) for evaluation in evaluations],
                     ignore_index=True)
    certificates = [evaluation.certify(non_isomorphic) for evaluation in evaluations
                    if evaluation.certify is not None and non_isomorphic]
    return rows, pd.concat(certificates, ignore_index=True) if certificates else None


def certify_method(name, method, cases):
    """Run one exact method on non-isomorphic pairs and time each certificate.

    Args:
        name: Key of the method in `NONLEARNED_METHODS`, recorded in every row.
        method: The method, `NONLEARNED_METHODS[name]`.
        cases: Frozen pairs whose planted permutation `P` is None.

    Returns:
        One row per pair. A match of a pair labeled non-isomorphic raises an error,
        because the pair set would be wrong.
    """
    if not method.exact:
        raise ValueError(f"{name} cannot certify that graphs are not isomorphic.")
    rows = []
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

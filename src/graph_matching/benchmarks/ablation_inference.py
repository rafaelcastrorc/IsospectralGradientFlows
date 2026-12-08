"""Run the frozen flow's step budgets and decode the same scores three ways."""

from dataclasses import dataclass
import operator
from time import perf_counter

import numpy as np
import torch

from ..data.permutations import permutation_matrix, round_scores, verify_indices
from ..models.flows import _batch_inputs
from ..solvers.anchor_search import assign_within_classes, joint_color_classes
from ..solvers.spectral import spectral_scores


FLOW_PERIOD = 30
FLOW_BUDGETS = (0, 10, 30, 60)
DECODERS = ("hungarian", "wl_hungarian", "wl_anchor")
FLOW_MODEL = "learned_flow_with_recovery"
RECOVERY_MODEL = "recovery_network"
SPECTRAL_MODEL = "spectral_score_network"


class FrozenModels:
    """Reuse the selected dataset's three strictly loaded Section 8 models."""

    def __init__(self, models, metadata):
        required = (FLOW_MODEL, RECOVERY_MODEL, SPECTRAL_MODEL)
        missing = [name for name in required if name not in models or name not in metadata]
        if missing:
            raise ValueError(f"Load the frozen weights for {', '.join(missing)} in Section 8.")
        self.models = {name: models[name] for name in required}
        self.metadata = {name: dict(metadata[name]) for name in required}
        for model in self.models.values():
            if model.training or any(parameter.requires_grad for parameter in model.parameters()):
                raise ValueError("The ablation needs frozen reference models in evaluation mode.")
        flow = self.models[FLOW_MODEL]
        if flow.steps != FLOW_PERIOD or len(flow.alpha) != FLOW_PERIOD or len(flow.beta) != FLOW_PERIOD:
            raise ValueError("Expected the reference flow trained on a 30-step schedule.")

    @torch.inference_mode()
    def initialize(self, batch, initializer):
        """Get the stored Haar start or the unrounded, orthogonal spectral alignment."""
        if initializer == "haar":
            return batch["T0"]
        if initializer != "spectral":
            raise ValueError(f"Unknown ablation initializer: {initializer!r}")
        spectral_model = self.models[SPECTRAL_MODEL]
        A, B, _, unbatched = _batch_inputs(batch["A"], batch["B"], batch["T0"],
                                         "cpu", next(spectral_model.parameters()).dtype)
        scores = spectral_scores(A, B)
        return scores[0] if unbatched else scores

    @torch.inference_mode()
    def score(self, batch, state, *, model, steps):
        """Return one correspondence matrix per pair, before permutation recovery."""
        if model == "flow":
            return self._flow_scores(batch, state, steps)
        if model == "score_only":
            result = self.models[RECOVERY_MODEL](batch["A"], batch["B"], state, return_path=False)
            return result["scores"].cpu().numpy()
        if model == "spectral_seed":
            return torch.as_tensor(state).cpu().numpy()
        if model == "spectral_score":
            network = self.models[SPECTRAL_MODEL]
            parameter = next(network.parameters())
            A, B, haar, unbatched = _batch_inputs(batch["A"], batch["B"], batch["T0"],
                                                parameter.device, parameter.dtype)
            spectral = torch.as_tensor(state, dtype=haar.dtype, device=haar.device)
            if unbatched:
                spectral = spectral[None]
            if spectral.shape != haar.shape:
                raise ValueError("The spectral and Haar starts must have identical shapes.")
            scores = network.refine_spectral_scores(A, B, haar, spectral)
            return (scores[0] if unbatched else scores).cpu().numpy()
        raise ValueError(f"Unknown ablation model: {model!r}")

    def _flow_scores(self, batch, state, steps):
        steps = operator.index(steps)
        if steps not in FLOW_BUDGETS:
            raise ValueError(f"Choose flow budgets from {FLOW_BUDGETS}.")
        flow = self.models[FLOW_MODEL]
        parameter = next(flow.parameters())
        A, B, theta, unbatched = _batch_inputs(batch["A"], batch["B"], state,
                                             parameter.device, parameter.dtype)
        identity = torch.eye(theta.shape[-1], dtype=theta.dtype, device=theta.device)
        for step in range(steps):
            # Ten steps are a true prefix. A second pass starts at the first learned update.
            index = step % FLOW_PERIOD
            theta = flow.flow_step(theta, A, B, identity, flow.alpha[index], flow.beta[index],
                                   (index + 1) / FLOW_PERIOD)
        scores = theta + flow.recovery(A, B, theta)
        return (scores[0] if unbatched else scores).cpu().numpy()


@dataclass(frozen=True)
class DecodeResult:
    permutation: np.ndarray | None
    seconds: float
    status: str
    anchor_guesses: int = 0


def _guess_anchors(A, B, scores, classes, restricted, limit):
    """Try single anchors in score order, retaining the unanchored candidate on exhaustion."""
    if verify_indices(A, B, restricted):
        return restricted, "wl_exact", 0
    ambiguous = [(rows, columns) for rows, columns in classes if len(rows) > 1]
    if not ambiguous or limit == 0:
        return restricted, "unanchored_wl_fallback", 0
    rows, columns = min(ambiguous, key=lambda pair: (len(pair[0]), pair[0][0]))
    row = rows[0]
    choices = columns[np.argsort(-scores[row, columns], kind="stable")[:limit]]
    for count, column in enumerate(choices, 1):
        refined = joint_color_classes(A, B, ((row, column),))
        candidate = assign_within_classes(scores, refined)
        if verify_indices(A, B, candidate):
            return candidate, "anchor_exact", count
    return restricted, "unanchored_wl_fallback", len(choices)


_UNSET = object()


def decode_scores(A_raw, B_raw, scores, *, decoders=DECODERS, max_anchor_guesses=4,
                  classes=_UNSET, refinement_seconds=0.0):
    """Decode one pair with fixed scores and report the cost of each requested method.

    Joint color classes can be supplied by the benchmark to share refinement across
    models. An incompatible partition produces no candidate for the WL methods.
    """
    limit = operator.index(max_anchor_guesses)
    if limit < 0:
        raise ValueError("The anchor-guess budget must be nonnegative.")
    decoders = tuple(dict.fromkeys(decoders))
    if unknown := set(decoders).difference(DECODERS):
        raise ValueError(f"Unknown ablation decoders: {sorted(unknown)}")
    started = perf_counter()
    A, B, scores = np.asarray(A_raw), np.asarray(B_raw), np.asarray(scores)
    if (A.ndim != 2 or not len(A) or A.shape != (len(A), len(A))
            or A.shape != B.shape or A.shape != scores.shape):
        raise ValueError("Expected equal nonempty square adjacency and score matrices.")
    finite = np.isfinite(scores).all()
    preparation = perf_counter() - started
    if not finite:
        return dict.fromkeys(decoders, DecodeResult(None, preparation, "nonfinite_scores"))

    results = {}
    if "hungarian" in decoders:
        started = perf_counter()
        plain = round_scores(scores)
        results["hungarian"] = DecodeResult(plain, preparation + perf_counter() - started, "decoded")
    if not set(decoders).difference(results):
        return results

    if classes is _UNSET:
        started = perf_counter()
        classes = joint_color_classes(A, B)
        refinement_seconds = perf_counter() - started
    wl_seconds = preparation + refinement_seconds
    if classes is None:
        incompatible = DecodeResult(None, wl_seconds, "incompatible_wl")
        results.update((name, incompatible) for name in decoders if name != "hungarian")
        return results

    started = perf_counter()
    restricted = assign_within_classes(scores, classes)
    wl = permutation_matrix(restricted)
    wl_seconds += perf_counter() - started
    if "wl_hungarian" in decoders:
        results["wl_hungarian"] = DecodeResult(wl, wl_seconds, "decoded")
    if "wl_anchor" in decoders:
        started = perf_counter()
        candidate, status, guesses = _guess_anchors(A, B, scores, classes, restricted, limit)
        anchored = wl if candidate is restricted else permutation_matrix(candidate)
        results["wl_anchor"] = DecodeResult(anchored, wl_seconds + perf_counter() - started,
                                             status, guesses)
    return results

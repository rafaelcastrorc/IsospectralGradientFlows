import numpy as np
import torch

from graph_matching.data.pairs import haar_orthogonal

from . import structural as refine
from .runtime import state
from .structural import evolve, local, propagate, standardized
from .trajectory import (
    Hybrid,
    Specialist,
    as_states,
    best_rounding,
    both,
    choose,
    decode,
    frames_for,
    improve,
    load_schedule,
    normalize,
    trajectories,
)


class SpecialistMatcher:
    def __init__(self, seed=0, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.base = load_schedule(f"parents/seed{seed}.pt", self.device).eval()
        self.specialist = Specialist(seed)
        ck = state(f"outputs/specialist_{seed}/best.pt")
        self.specialist.load_state_dict(ck["model"])
        self.specialist.to(self.device).eval()
        self.step = ck["step"]


class DualMatcher:
    def __init__(self, checkpoint="best", device=None):
        if checkpoint not in ("last", "best", "initial"):
            raise ValueError(checkpoint)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.h = Hybrid(0)
        ck = state(f"outputs/hybrid_0/{checkpoint}.pt")
        self.step = ck["step"]
        self.h.load_state_dict(ck["model"])
        self.h = self.h.to(self.device).eval()


class RefinedMatcher:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.specialists = [
            SpecialistMatcher(seed=i, device=self.device) for i in range(5)
        ]
        self.dual = DualMatcher(device=self.device)

    @torch.inference_mode()
    def __call__(
        self,
        A,
        B,
        seed=811,
        T0=None,
    ):
        a, b = [np.asarray(g, dtype=np.float32) for g in (A, B)]
        if a.ndim != 2 or a.shape != b.shape or a.shape[0] != a.shape[1] or len(a) < 2:
            raise ValueError("Expected equally sized square matrices.")
        for g in (a, b):
            if (
                np.any(g.diagonal())
                or not np.array_equal(g, g.T)
                or not np.isin(g, [0, 1]).all()
            ):
                raise ValueError("Expected simple, undirected binary graphs.")
        if not a.any() or not b.any():
            raise ValueError("Each graph needs an edge.")
        r = dict(A=normalize(a), B=normalize(b), A_obj=a, B_obj=b)
        f = frames_for([r], self.device)
        pp = np.stack(
            [
                decode(
                    r,
                    trajectories(f, m.base, specialist=m.specialist if extra else None)[
                        0
                    ],
                )
                for extra in (True, False)
                for m in self.specialists
            ]
        )
        T = (
            haar_orthogonal(len(a), np.random.default_rng(seed))
            if T0 is None
            else np.asarray(T0, dtype=np.float32)
        )
        if T.shape != a.shape or not np.isfinite(T).all():
            raise ValueError("Invalid starting matrix.")
        h = self.dual.h
        z = as_states(both(h(f, h.prep(f, torch.tensor(T[None], device=self.device)))))[
            0
        ].astype(float)
        mats = dict(
            scores=z[38],
            opposite_scores=z[51],
            flow_scores=z[52],
            flow_opposite_scores=z[53],
            stochastic_scores=z[12],
            stochastic_spectral_scores=z[25],
        )
        p = h.base.decode(dict(A_raw=a, B_raw=b), mats).argmax(1)
        q = improve(
            r, choose(r, [p, best_rounding(r, z[:26])[0], best_rounding(r, z[26:])[0]])
        )
        bank, stats = refine.infer(a, b, pp)
        answers = refine.choose(a, b, pp, q, bank)
        initial = answers[-1]
        edge = local(a, b, pp) if refine.err(a, b, initial) > 2 else None

        def corrected(p):
            e = refine.err(a, b, p)
            if e > 2 and edge is not None and refine.err(a, b, edge) < e:
                return edge
            return p

        if refine.err(a, b, initial) <= 2:
            return initial
        v = refine.vote(pp)
        q = propagate(a, b, standardized(a), standardized(b), v)
        p0 = evolve(a, b, initial, v, 0)
        p1 = evolve(a, b, q, v, 0, seed=13828)
        return corrected(min((p0, q, p1), key=lambda p: refine.err(a, b, p)))

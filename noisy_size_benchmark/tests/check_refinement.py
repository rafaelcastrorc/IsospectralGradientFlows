"""Checks for FAQ started from model scores, on the validation split."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import numpy as np
import torch

import methods
import metrics
import noise
import template

ns = template.load()
noisy = noise.make_noisy_cases(template.load_data()["validation_cases"], ns, levels=("clean", "5%"), draws=1)

# Starts are doubly stochastic for every temperature and score scale
rng = np.random.default_rng(0)
for n in (2, 16, 64):
    for scale in (0.01, 1, 100):
        for temperature in (0.1, 2.0):
            for mix in (0.0, 0.5):
                P0 = methods.faq_start(scale * rng.normal(size=(n, n)), ns, temperature, mix)
                assert (P0 >= 0).all() and np.allclose(P0.sum(0), 1, atol=1e-9) and np.allclose(P0.sum(1), 1, atol=1e-9)
print("doubly stochastic starts: ok")

# Constant scores give the barycenter, and FAQ from that matrix is the same as plain FAQ
for case in noisy:
    n = case["n"]
    assert np.allclose(methods.faq_start(np.zeros((n, n)), ns), 1 / n, atol=1e-12)
    assert np.array_equal(methods.faq(case["A_raw"], case["B_raw"], np.ones((n, n)) / n),
                          methods.faq(case["A_raw"], case["B_raw"]))
print("constant scores and plain FAQ: ok")

# The unweighted graphs are recovered from the normalized ones
for case in noisy:
    assert np.array_equal(case["A"] > 0, case["A_raw"] == 1) and np.array_equal(case["B"] > 0, case["B_raw"] == 1)
print("graphs from normalized adjacency: ok")

# Orientation: starting from the planted permutation keeps a true match on clean pairs; its transpose does not
clean = [c for c in noisy if c["level"] == "clean"]
planted = [methods.faq(c["A_raw"], c["B_raw"], methods.faq_start(10 * c["P"], ns, 1.0, 0.0)) for c in clean]
transposed = [methods.faq(c["A_raw"], c["B_raw"], methods.faq_start(10 * c["P"].T, ns, 1.0, 0.0)) for c in clean]
hits, wrong = (sum(metrics.score(c, P)["clean_match"] for c, P in zip(clean, Ps)) for Ps in (planted, transposed))
assert hits == len(clean) and wrong < len(clean)
print(f"start at the planted permutation: {hits}/{len(clean)} true matches (transposed: {wrong})")

# Non-finite scores give no permutation
broken = methods.FAQRefinement(lambda A, B, T0: torch.full_like(A, float("nan")), ns)
assert all(P_hat is None for P_hat, _ in methods.run_model(broken, noisy[:4], ns))
print("all checks passed")

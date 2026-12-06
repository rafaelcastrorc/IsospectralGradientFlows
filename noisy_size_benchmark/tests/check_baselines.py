"""Checks for GRAMPA and degree profile matching, on the validation split."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import numpy as np
from scipy.stats import wasserstein_distance

import methods
import metrics
import noise
import template

ns = template.load()
noisy = noise.make_noisy_cases(template.load_data()["validation_cases"], ns, levels=("clean", "5%"), draws=1)
rng = np.random.default_rng(0)

# Degree profile distances equal the Wasserstein-1 distance between neighbor out-degrees
for case in noisy[::25]:
    A, B = case["A_raw"], case["B_raw"]
    D = np.abs(methods.degree_profiles(A)[:, None] - methods.degree_profiles(B)[None]).sum(-1)
    for i, j in rng.integers(len(A), size=(20, 2)):
        if A[i].any() and B[j].any():
            u, v = (A.sum(1) - 1)[A[i] == 1], (B.sum(1) - 1)[B[j] == 1]
            assert np.isclose(D[i, j], wasserstein_distance(u, v)), (case["case_id"], i, j)
print("degree profile distances: ok")

# Relabeling B relabels the columns of both score matrices; both methods return permutations
for case in noisy:
    A, B = case["A_raw"], case["B_raw"]
    Q = np.eye(len(B), dtype=B.dtype)[rng.permutation(len(B))]
    S, S_relabeled = methods.grampa_scores(A, B), methods.grampa_scores(A, Q @ B @ Q.T)
    assert np.allclose(S_relabeled, S @ Q.T, atol=1e-8 * np.abs(S).max())
    assert np.array_equal(methods.degree_profiles(Q @ B @ Q.T), Q @ methods.degree_profiles(B))
    assert metrics.is_permutation(methods.grampa(A, B)) and metrics.is_permutation(methods.degree_profile(A, B))
print("relabeling and permutations: ok")

# Orientation: on clean pairs the answer maps A onto B
clean = [c for c in noisy if c["level"] == "clean"]
for name, solver in (("GRAMPA", methods.grampa), ("degree profile", methods.degree_profile)):
    hits = sum(metrics.score(c, solver(c["A_raw"], c["B_raw"]))["clean_match"] for c in clean)
    flipped = sum(metrics.score(c, solver(c["A_raw"], c["B_raw"]).T)["clean_match"] for c in clean)
    assert hits > flipped
    print(f"{name}: {hits}/{len(clean)} clean pairs matched (transposed answer: {flipped})")
print("all checks passed")

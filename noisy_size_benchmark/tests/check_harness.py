"""Checks for the noise generator, metrics and method wrappers on the validation split."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import numpy as np
import pynauty

import methods
import metrics
import noise
import template

ns = template.load()
cases = template.load_data()["validation_cases"]

# Noise generator
for case in cases:
    m = int(case["B_raw"].sum() // 2)
    for level in noise.LEVELS:
        rng = np.random.default_rng(noise.case_seed(case["case_id"], level, 0, 1))
        B, removed, added = noise.perturb(case["B_raw"], level, rng)
        r = noise.swaps(level, m)
        expected = {"clean": 0, "1 swap": 1}
        assert r == (expected[level] if level in expected else max(1, round(float(level.rstrip("%")) / 100 * m)))
        assert np.array_equal(B, B.T) and not np.diag(B).any() and np.isin(B, [0, 1]).all()
        assert removed == min(r, m) and added == min(r, len(B) * (len(B) - 1) // 2 - m)
        assert int(B.sum() // 2) == m - removed + added
        assert int(np.triu(B != case["B_raw"], 1).sum()) == removed + added
        if level == "clean":
            assert np.array_equal(B, case["B_raw"])
a = noise.perturb(cases[0]["B_raw"], "10%", np.random.default_rng(noise.case_seed("x", "10%", 0, 1)))[0]
b = noise.perturb(cases[0]["B_raw"], "10%", np.random.default_rng(noise.case_seed("x", "10%", 0, 1)))[0]
c = noise.perturb(cases[0]["B_raw"], "10%", np.random.default_rng(noise.case_seed("x", "10%", 1, 1)))[0]
assert np.array_equal(a, b) and not np.array_equal(a, c)
symmetric_names = {c["name"] for c in cases if noise.fully_symmetric(c["B_raw"])}
assert symmetric_names == {"complete"}, symmetric_names
print("noise generator: ok")

# Noisy cases keep A, P, T0 and planted mismatches equal the number of changed pairs
cases = [c for c in cases if not noise.fully_symmetric(c["B_raw"])]
noisy = noise.make_noisy_cases(cases, ns, draws=2)
assert len(noisy) == len(cases) * (1 + 2 * (len(noise.LEVELS) - 1))
assert len({c["noisy_case_id"] for c in noisy}) == len(noisy)
for c in noisy:
    s = metrics.score(c, c["P"])
    assert s["planted_mismatches"] == c["removed"] + c["added"]
    assert s["clean_match"] and s["as_good_as_planted"]
    assert np.isclose(s["edge_correctness"], s["planted_edge_correctness"])
    if c["unique"]:
        assert s["node_accuracy"] == 1.0
    assert np.isclose(c["B"], ns["normalize_adjacency"](c["B_raw"])).all()
for original, c in zip(cases, noisy[:len(cases)]):
    assert c["level"] == "clean" and np.array_equal(c["A"], original["A"]) and np.array_equal(c["B"], original["B"])
print("noisy cases and metrics on planted P: ok")

# Metrics on an automorphism of B and on a wrong permutation
symmetric = next(c for c in noisy if c["level"] == "clean" and not c["unique"])
G = pynauty.Graph(len(symmetric["B_clean_raw"]), adjacency_dict={
    i: np.flatnonzero(row).tolist() for i, row in enumerate(symmetric["B_clean_raw"])})
generator = np.asarray(pynauty.autgrp(G)[0][0])
S = np.eye(len(generator), dtype=np.float32)[generator]
assert np.array_equal(S @ symmetric["B_clean_raw"] @ S.T, symmetric["B_clean_raw"])
assert metrics.score(symmetric, symmetric["P"] @ S)["clean_match"]
asym = next(c for c in noisy if c["level"] == "clean" and c["unique"])
wrong = asym["P"][np.r_[1, 0, 2:len(asym["P"])]]
s = metrics.score(asym, wrong)
assert not s["clean_match"] and s["node_accuracy"] == (len(wrong) - 2) / len(wrong)
s = metrics.score(asym, None)
assert not s["valid"] and not s["clean_match"] and s["edge_correctness"] == 0
print("metrics on automorphisms, wrong and missing permutations: ok")

# Clean-level parity with the template evaluation
clean = [c for c in noisy if c["level"] == "clean"]
registry = methods.build(ns)
for name in ("learned flow + recovery", "recovery only", "spectral score model", "Brockett flow"):
    _, model = registry[name]
    ours = [metrics.score(c, P)["clean_match"] for c, (P, _) in zip(clean, methods.run_model(model, clean, ns))]
    reference = ns["evaluate_model"](model, cases, "cpu").set_index("case_id").loc[[c["case_id"] for c in cases], "correct"]
    assert ours == reference.tolist(), name
    print(f"parity {name}: {sum(ours)}/{len(ours)}")
ours = [metrics.score(c, P)["clean_match"] for c, (P, _) in zip(clean, methods.run_solver(registry["spectral matching"][1], clean))]
reference = ns["evaluate_solver"](ns["spectral_match"], cases, name="spectral matching")["correct"].tolist()
assert ours == reference
print(f"parity spectral matching vs template spectral_match: {sum(ours)}/{len(ours)}")
ours = [metrics.score(c, P)["clean_match"] for c, (P, _) in zip(clean, methods.run_solver(registry["nauty"][1], clean))]
assert all(ours)
ours = [metrics.score(c, P)["clean_match"] for c, (P, _) in zip(clean, methods.run_solver(registry["FAQ"][1], clean))]
print(f"FAQ clean: {sum(ours)}/{len(ours)}")

# FAQ with restarts is deterministic and never worse than one barycenter run on mismatches
for c in [x for x in noisy if x["level"] == "5%"][:40]:
    one, many = methods.faq(c["A_raw"], c["B_raw"]), methods.faq_restarts(c["A_raw"], c["B_raw"])
    assert np.array_equal(many, methods.faq_restarts(c["A_raw"], c["B_raw"]))
    assert metrics.score(c, many)["mismatches"] <= metrics.score(c, one)["mismatches"]
print("FAQ restarts: ok")

# Larger pairs: template recipe, deterministic rebuild, A = P B P^T, orthogonal T0, connected, unique flag
import networkx as nx
import larger
big = larger.evaluation_cases("larger")
assert [c["case_id"] for c in big] == [c["case_id"] for c in larger.build(ns)["test_cases"]]
assert len({c["graph_id"] for c in big}) == len(big)
counts = {}
for c in big:
    assert np.array_equal(c["A_raw"], c["P"] @ c["B_raw"] @ c["P"].T)
    assert np.allclose(c["T0"] @ c["T0"].T, np.eye(c["n"]), atol=1e-4)
    assert nx.is_connected(nx.from_numpy_array(c["B_raw"]))
    assert c["unique"] == ns["has_unique_correspondence"](c["B_raw"])
    counts[(c["n"], c["family"])] = counts.get((c["n"], c["family"]), 0) + 1
assert all(counts[(n, f)] == 64 for n in larger.SIZES for f in ("random", "sbm", "regular", "tree"))
print(f"larger pairs: {len(big)}, {dict(sorted(counts.items()))}")
print("all checks passed")

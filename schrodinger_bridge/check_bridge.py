"""Check the wrapper and the sampler on validation pairs. Use --placeholder to run without a trained model."""
import os
import sys
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent.parent / "noisy_size_benchmark"
sys.path.insert(0, str(BENCHMARK / "harness"))
(BENCHMARK / "work").mkdir(exist_ok=True)
os.chdir(BENCHMARK / "work")

import numpy as np

import bridge
import methods
import metrics
import template

registry = bridge.build(placeholder="--placeholder" in sys.argv)
ns = template.load()
cases = template.load_data()["validation_cases"]


def perms(model, chosen, **options):
    return [P.argmax(1).tolist() for P, _ in methods.run_model(model, chosen, ns, **options)]


# The recovery-only network must give the same answers through the wrapper as on its own.
network = template.load_models(ns)["recovery only"]
wrapped = bridge.BridgeModel(lambda a, b, t, steps: network(a, b, t)["scores"], steps=1)


def solved(model):
    return [metrics.score(dict(c, B_clean_raw=c["B_raw"]), P)["clean_match"]
            for c, (P, _) in zip(cases, methods.run_model(model, cases, ns))]


direct, through = solved(network), solved(wrapped)
assert direct == through, f"{sum(a != b for a, b in zip(direct, through))} pairs differ"
print(f"wrapper reproduces recovery only: {sum(through)}/{len(cases)}")

# One pair of each size and family is enough to check how the sampler uses randomness.
sample = list({(c["n"], c["family"]): c for c in cases}.values())
rng = np.random.default_rng(0)
new_start = [dict(c, T0=ns["haar_orthogonal"](c["n"], rng)) for c in sample]
for name, (_, model) in registry.items():
    first = perms(model, sample)
    assert first == perms(model, sample), f"{name}: the same start gave a different answer"
    assert first == perms(model, sample, batch_size=1), f"{name}: the answer depends on the batch size"
    changed = sum(a != b for a, b in zip(first, perms(model, new_start)))
    assert changed, f"{name}: a new start never changes the answer, so extra tries are wasted"
    print(f"{name}: reproducible; a new start changes the answer on {changed}/{len(sample)} pairs")
print("all checks passed")

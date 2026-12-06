"""Validation pairs: how to start FAQ from the bridge's scores Q o Q, with 1 and 50 bridge steps.

exp:   Sinkhorn of exp(scores / temperature), as for the models in ../noisy_size_benchmark (check_faq_start.py there).
power: Sinkhorn of scores ** (1 / temperature). Q o Q is already doubly stochastic, so temperature 1 starts at Q o Q.
"""
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent / "noisy_size_benchmark"
sys.path.insert(0, str(BENCHMARK / "harness"))
(BENCHMARK / "work").mkdir(exist_ok=True)
os.chdir(BENCHMARK / "work")

import numpy as np
import pandas as pd
import torch

import bridge
import methods
import metrics
import noise
import template

STEPS = (1, 50)
STARTS = [("exp", t) for t in (0.03, 0.1, 0.3, 2.0)] + [("power", t) for t in (0.5, 1.0, 2.0)]

ns = template.load()
noisy = noise.make_noisy_cases(template.load_data()["validation_cases"], ns)

# The bridge scores take most of the time; keep them in the benchmark's work folder, keyed by the weights.
weights = hashlib.sha256(bridge.CHECKPOINT.read_bytes()).hexdigest()[:12]
cache = Path(f"bridge_scores_validation_{weights}.pt")
if cache.exists():
    all_scores = torch.load(cache, weights_only=True)
else:
    all_scores = {}
    for name, (_, model) in bridge.build(STEPS).items():
        dtype = ns["model_dtype"](model)  # the same dtype as in run_model, so the same seeds as in run.py
        with torch.inference_mode():
            all_scores[name] = [model(*(torch.as_tensor(case[k], dtype=dtype)[None] for k in ("A", "B", "T0")))[0]
                                for case in noisy]
    torch.save(all_scores, cache)

rows = []
for name, scores_list in all_scores.items():
    for case, scores in zip(noisy, scores_list):
        scores = scores.double().numpy()
        info = dict(method=name, level=case["level"], case_id=case["case_id"])
        rows.append(dict(info, start="no FAQ", temperature=np.nan, mix=np.nan,
                         **metrics.score(case, ns["round_scores"](scores))))
        for family, temperature in STARTS:
            logits = scores if family == "exp" else np.log(np.maximum(scores, 1e-12))
            for mix in (0.0, 0.5):
                P_hat = methods.faq(case["A_raw"], case["B_raw"], methods.faq_start(logits, ns, temperature, mix))
                rows.append(dict(info, start=family, temperature=temperature, mix=mix, **metrics.score(case, P_hat)))

keys = ["method", "start", "temperature", "mix", "level"]
cases = pd.DataFrame(rows).groupby(keys + ["case_id"], dropna=False)[["clean_match", "edge_correctness"]].mean()
table = (100 * cases.groupby(keys, dropna=False).mean()).round(2)
table.to_csv(HERE / "results/faq_start_validation.csv")
pd.set_option("display.width", 200)
print(table.clean_match.unstack("level")[list(noise.LEVELS)].to_string())
print("\nmean clean match over all levels")
print(table.clean_match.groupby(keys[:-1], dropna=False).mean().round(2).sort_values(ascending=False).to_string())

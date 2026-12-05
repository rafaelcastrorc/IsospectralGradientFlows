"""Validation pairs: temperature and barycenter weight of the FAQ start built from model scores."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import pandas as pd
import torch

import methods
import metrics
import noise
import template

ns = template.load()
noisy = noise.make_noisy_cases(template.load_data()["validation_cases"], ns)
registry = methods.build(ns)

rows = []
for name in ("learned flow + recovery", "spectral score model"):
    model = registry[name][1]
    for case in noisy:
        with torch.inference_mode():
            scores = ns["output_scores"](model(*(torch.as_tensor(case[k])[None] for k in ("A", "B", "T0"))))[0].numpy()
        for temperature in (0.2, 0.5, 1.0, 2.0, 5.0):
            for mix in (0.0, 0.5):
                P_hat = methods.faq(case["A_raw"], case["B_raw"], methods.faq_start(scores, ns, temperature, mix))
                rows.append(dict(method=name, temperature=temperature, mix=mix, level=case["level"],
                                 case_id=case["case_id"], **metrics.score(case, P_hat)))
keys = ["method", "temperature", "mix", "level"]
cases = pd.DataFrame(rows).groupby(keys + ["case_id"])[["clean_match", "edge_correctness"]].mean()
table = (100 * cases.groupby(keys).mean()).round(2)
table.to_csv(ROOT / "results/faq_start_validation.csv")
print(table.clean_match.unstack("level")[list(noise.LEVELS)].to_string())
print("\nmean clean match over both models and all levels")
print(table.clean_match.groupby(["temperature", "mix"]).mean().round(2).sort_values(ascending=False).to_string())

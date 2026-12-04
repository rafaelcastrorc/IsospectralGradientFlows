"""Learned models on noisy validation pairs: noisy B scaled by its own spectral radius vs. by the radius of A."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import numpy as np
import pandas as pd

import methods
import metrics
import noise
import template

ns = template.load()
cases = template.load_data()["validation_cases"]
noisy = noise.make_noisy_cases(cases, ns, levels=("1 swap", "5%"), draws=3)
shared = [dict(c, B=(c["B_raw"] / np.abs(np.linalg.eigvalsh(c["A_raw"].astype(np.float64))).max()).astype(np.float32))
          for c in noisy]
registry = methods.build(ns)

rows = []
for name in ("learned flow + recovery", "recovery only", "spectral score model"):
    model = registry[name][1]
    for scaling, subset in (("own radius", noisy), ("radius of A", shared)):
        for case, (P_hat, _) in zip(subset, methods.run_model(model, subset, ns)):
            rows.append(dict(method=name, scaling=scaling, level=case["level"], **metrics.score(case, P_hat)))
frame = pd.DataFrame(rows)
table = (100 * frame.groupby(["method", "level", "scaling"])[["clean_match", "node_accuracy"]].mean()).round(1)
print(table.unstack("scaling").to_string())
table.to_csv(ROOT / "results/noise_scaling_check_validation.csv")

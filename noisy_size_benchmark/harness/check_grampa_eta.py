"""Validation pairs: GRAMPA with several values of eta."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import pandas as pd

import methods
import metrics
import noise
import template

ns = template.load()
noisy = noise.make_noisy_cases(template.load_data()["validation_cases"], ns)

rows = []
for case in noisy:
    for eta in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        P_hat = methods.grampa(case["A_raw"], case["B_raw"], eta)
        rows.append(dict(eta=eta, level=case["level"], case_id=case["case_id"], **metrics.score(case, P_hat)))
cases = pd.DataFrame(rows).groupby(["eta", "level", "case_id"])[["clean_match", "edge_correctness"]].mean()
table = (100 * cases.groupby(["eta", "level"]).mean()).round(2)
table.to_csv(ROOT / "results/grampa_eta_validation.csv")
print(table.clean_match.unstack("level")[list(noise.LEVELS)].to_string())
print("\nmean clean match over all levels")
print(table.clean_match.groupby("eta").mean().round(2).sort_values(ascending=False).to_string())

"""Evaluate all methods on noisy copies of one evaluation split; write per-pair rows."""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import pandas as pd

import methods
import metrics
import noise
import larger
import template

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=("validation", "test", "larger"), required=True)
parser.add_argument("--draws", type=int, default=3)
parser.add_argument("--levels", nargs="+", default=list(noise.LEVELS))
parser.add_argument("--methods", nargs="+", default=None)
parser.add_argument("--out", default=None)
args = parser.parse_args()
out = ROOT / (args.out or f"results/noise_{args.split}_rows.csv")
assert out.parent.is_dir(), f"output folder {out.parent} does not exist"

ns = template.load()
cases = larger.evaluation_cases(args.split)
noisy = noise.make_noisy_cases(cases, ns, levels=args.levels, draws=args.draws)
registry = methods.build(ns)
names = args.methods or list(registry)
kept = len({c["case_id"] for c in noisy})
print(f"{args.split}: {len(cases)} cases, {len(cases) - kept} fully symmetric skipped, "
      f"{len(noisy)} noisy pairs, methods: {names}", flush=True)

KEYS = ("noisy_case_id", "case_id", "family", "n", "name", "unique", "level", "draw", "removed", "added", "edges",
        "noisy_isomorphic", "noisy_connected")
rows = []
for name in names:
    kind, method = registry[name]
    subset = [c for c in noisy if c["level"] == "clean"] if name == "nauty" else noisy
    started = time.time()
    results = methods.run_model(method, subset, ns) if kind == "model" else methods.run_solver(method, subset)
    for case, (P_hat, seconds) in zip(subset, results):
        rows.append(dict({k: case[k] for k in KEYS}, method=name, seconds=seconds, **metrics.score(case, P_hat)))
    print(f"  {name}: {len(subset)} pairs in {time.time() - started:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)

print("wrote", out)

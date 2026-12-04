"""Evaluate start-dependent models with several random starts per noisy pair; keep the fewest mismatched pairs."""
import argparse
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
os.chdir(ROOT / "work")

import numpy as np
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
parser.add_argument("--methods", nargs="+",
                    default=["spectral score model", "recovery only", "Brockett flow", "learned flow + recovery"])
parser.add_argument("--starts", type=int, default=10)
parser.add_argument("--budgets", type=int, nargs="+", default=[1, 3, 10])
parser.add_argument("--parts", default=None)
parser.add_argument("--out", default=None)
args = parser.parse_args()
out = ROOT / (args.out or f"results/multistart_{args.split}_rows.csv.gz")
assert out.parent.is_dir(), f"output folder {out.parent} does not exist"
assert max(args.budgets) <= args.starts

KEYS = ("noisy_case_id", "case_id", "family", "n", "name", "unique", "level", "draw", "removed", "added", "edges",
        "noisy_isomorphic", "noisy_connected")


def start_matrix(case, k, ns):
    """Start k: the case's own T0 for k = 0, otherwise a Haar orthogonal matrix seeded by pair and k."""
    if k == 0:
        return case["T0"]
    seed = int.from_bytes(hashlib.sha256(f"{case['noisy_case_id']}|start {k}".encode()).digest()[:8], "little")
    return ns["haar_orthogonal"](case["n"], np.random.default_rng(seed))


def label(name, budget):
    return name if budget == 1 else f"{name}, {budget} starts"


ns = template.load()
cases = larger.evaluation_cases(args.split)
noisy = noise.make_noisy_cases(cases, ns, levels=args.levels, draws=args.draws)
ids = [c["noisy_case_id"] for c in noisy]
registry = methods.build(ns)
parts = Path(args.parts or ROOT / f"results/multistart_parts/{args.split}")
print(f"{args.split}: {len(noisy)} noisy pairs, {args.starts} starts, methods: {args.methods}", flush=True)

rows = []
for name in args.methods:
    kind, model = registry[name]
    assert kind == "model"
    folder = parts / name.replace(" ", "_").replace("+", "and")
    folder.mkdir(parents=True, exist_ok=True)
    per_start = []
    for k in range(args.starts):
        path = folder / f"start_{k}.pkl"
        if path.exists():
            saved = pickle.load(open(path, "rb"))
            assert saved["ids"] == ids, f"{path} was made for different pairs"
        else:
            started = time.time()
            inputs = [dict(c, T0=start_matrix(c, k, ns)) for c in noisy]
            results = methods.run_model(model, inputs, ns)
            saved = dict(ids=ids, perms=[None if P is None else P.argmax(1).astype(np.int16) for P, _ in results],
                         seconds=[s for _, s in results])
            pickle.dump(saved, open(path, "wb"))
            print(f"  {name}, start {k}: {time.time() - started:.0f}s", flush=True)
        per_start.append(saved)

    for i, case in enumerate(noisy):
        scores, elapsed = [], 0.0
        for k in range(args.starts):
            perm = per_start[k]["perms"][i]
            P_hat = None if perm is None else np.eye(case["n"], dtype=case["A_raw"].dtype)[perm]
            scores.append(metrics.score(case, P_hat))
        mismatches = [s["mismatches"] if s["valid"] else np.inf for s in scores]
        for budget in args.budgets:
            best = int(np.argmin(mismatches[:budget]))
            rows.append(dict({key: case[key] for key in KEYS}, method=label(name, budget), starts=budget,
                             chosen_start=best, seconds=sum(per_start[k]["seconds"][i] for k in range(budget)),
                             clean_match_any_start=any(s["clean_match"] for s in scores[:budget]),
                             **scores[best]))
    print(f"  {name}: scored", flush=True)

pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out)

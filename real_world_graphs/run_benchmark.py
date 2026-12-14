"""Run the shared comparison on real-world pairs: polymers (OPC) and NCI molecules.

Uses main's `graph_matching` package and trained weights (reference dataset, latest
round; no retraining, no setting chosen on these pairs).

- noise: the isomorphic pairs with B-side edge swaps from `make_noisy_cases`, at main's
  noise levels and seed, for the same methods main's own noise benchmark runs
  (`baseline_evaluations(..., noise=True)`).
- negatives: the transfer sets' own negatives and the hard negatives of
  build_hard_negatives.py; see decision() for what is measured on them.
- clean: optional. main already stores every method's clean rows on these sets in
  benchmark_results/<dataset>/transfer_*.

    python real_world_graphs/run_benchmark.py                       # noise + negatives
    python real_world_graphs/run_benchmark.py --parts clean         # clean rows as well
    python real_world_graphs/run_benchmark.py --limit 5 --out runs/smoke
"""
import argparse
import gc
import os
from pathlib import Path
import sys
import time

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
# main runs nonlearned methods with joblib processes=-1 (one worker per CPU). Cap the
# workers so a 16-GB machine does not run out of memory on the 256-vertex polymers; set
# RWG_WORKERS to change it. Must be set before joblib/loky is imported.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", os.environ.get("RWG_WORKERS", "3"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from graph_matching.benchmarks.methods import (  # noqa: E402
    FIXED_FLOWS, NONLEARNED_METHODS, TRAINED_MODELS, add_individualizing_decoder,
    baseline_evaluations, certify_method, evaluate_baselines,
)
from graph_matching.benchmarks.noise_benchmark import label_noisy_rows, make_noisy_cases  # noqa: E402
from graph_matching.benchmarks.noise_inputs import spectral_radius  # noqa: E402
from graph_matching.models.assignment_flow import AssignmentFlow  # noqa: E402
from graph_matching.models.flows import FixedFlow  # noqa: E402
from graph_matching.training.weight_rounds import load_latest_rounds  # noqa: E402
from rwg.data import hard_negative_cases, transfer_cases  # noqa: E402
from rwg.invariants import cospectral, same_degree_sequence, wl_equivalent  # noqa: E402

REFERENCE_DATASET = "9624d142d7f6d6f3f1ba5aff"
SETTINGS = dict(recovery_method="hungarian", sinkhorn_temperature=0.1, sinkhorn_iterations=50,
                batch_size=4)
ANCHOR_STATES = 32
# main's noise benchmark: the same levels (clean is run separately) and base seed.
NOISE_LEVELS = ("1 swap", "2%", "5%", "10%", "20%")
NOISE_SEED = 20261203


def load_models(device):
    """Latest round of every trained model, as main's notebook loads them."""
    models, checkpoints, missing = load_latest_rounds(
        TRAINED_MODELS, HERE.parent / "trained_weights", REFERENCE_DATASET, seed=0, device=device)
    add_individualizing_decoder(models, checkpoints)
    models["assignment_support"] = AssignmentFlow(learned=False).to(device).eval().requires_grad_(False)
    for name, flow in FIXED_FLOWS.items():
        models[name] = FixedFlow(steps=flow.steps, step_size=flow.step_size,
                                 penalty=flow.penalty).to(device).eval().requires_grad_(False)
    if missing:
        print(f"no weights for {missing}")
    return models


def evaluations_for(models, device, *, noise):
    return baseline_evaluations(models, list(NONLEARNED_METHODS), device=device, seed=0,
                                anchor_states=ANCHOR_STATES, settings=SETTINGS, noise=noise)


def run(models, cases, device, *, noise):
    rows, _ = evaluate_baselines(evaluations_for(models, device, noise=noise), cases)
    return rows


def run_chunked(models, cases, device, parts, tag, *, noise, chunk):
    """Evaluate one method and `chunk` pairs at a time, saving each piece to `parts`.

    A piece already on disk is skipped, so an interrupted run resumes where it stopped and
    the memory in use never covers more than one method and one chunk of pairs.
    """
    parts.mkdir(parents=True, exist_ok=True)
    frames = []
    for evaluation in evaluations_for(models, device, noise=noise):
        for start in range(0, len(cases), chunk):
            path = parts / f"{tag}__{evaluation.name}__{start:04d}.csv.gz"
            if not path.is_file():
                rows = evaluation.evaluate(cases[start:start + chunk])
                rows.to_csv(path, index=False)
                del rows
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            frames.append(pd.read_csv(path, low_memory=False))
        print(f"  {tag} {evaluation.name} done", flush=True)
    return pd.concat(frames, ignore_index=True)


def decision(cases):
    """What each test answers on non-isomorphic pairs.

    A matching method only says "isomorphic" with a verified permutation, so it can never
    accept a non-isomorphic pair: its decision accuracy on negatives is 100% by
    construction. The tests that can be fooled are the cheap invariants used to screen
    pairs before matching: degree sequence, 1-WL color histogram, and adjacency spectrum
    (the `spectral` method's own check). Exact methods (nauty, bliss) certify every
    negative; their time is recorded.
    """
    rows = []
    for case in cases:
        A, B = case["A_raw"], case["B_raw"]
        prefix = case["name"].split("-")[0]
        rows.append(dict(case_id=case["case_id"], family=case["family"], n=case["n"],
                         tier=prefix if prefix in ("wl", "degree") else "transfer_negative",
                         degree_rejects=not same_degree_sequence(A, B),
                         wl_rejects=not wl_equivalent(A, B),
                         spectrum_rejects=not cospectral(A, B)))
    table = pd.DataFrame(rows)
    certificates = pd.concat([certify_method(name, NONLEARNED_METHODS[name], cases)
                              for name in ("nauty", "bliss")], ignore_index=True)
    seconds = certificates.pivot_table(index="case_id", columns="method", values="seconds")
    return table.merge(seconds.add_suffix("_seconds").reset_index(), on="case_id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=["polymer", "nci"])
    parser.add_argument("--parts", nargs="+", default=["noise", "negatives"],
                        choices=["clean", "noise", "negatives"])
    parser.add_argument("--noise", nargs="*", default=list(NOISE_LEVELS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--chunk", type=int, default=25, help="pairs per saved piece")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = load_models(device) if {"clean", "noise"} & set(args.parts) else {}
    print(f"device {device}; models {sorted(models)}", flush=True)

    for key in args.sets:
        cases = transfer_cases(key)
        gc.collect()
        positives = [c for c in cases if c["P"] is not None][:args.limit]
        negatives = [c for c in cases if c["P"] is None][:args.limit]
        started = time.time()
        if "clean" in args.parts:
            rows = run_chunked(models, positives, device, out / "parts" / key, "clean",
                               noise=False, chunk=args.chunk).assign(set=key, level="clean")
            rows.to_csv(out / f"{key}_clean_rows.csv.gz", index=False)
            print(f"{key} clean: {len(rows)} rows, {time.time() - started:.0f}s", flush=True)
        if "noise" in args.parts:
            frames = []
            for level in args.noise:
                noisy = make_noisy_cases(positives, level, 0, NOISE_SEED, spectral_radius)
                rows = run_chunked(models, noisy, device, out / "parts" / key, level.replace(" ", "_").replace("%", "pct"),
                                   noise=True, chunk=args.chunk)
                frames.append(label_noisy_rows(rows, noisy, key, level, 0).assign(set=key))
                pd.concat(frames, ignore_index=True).to_csv(out / f"{key}_noise_rows.csv.gz",
                                                            index=False)
                print(f"{key} {level}: {time.time() - started:.0f}s", flush=True)
        if "negatives" in args.parts:
            hard = hard_negative_cases(key)[:args.limit]
            decision(negatives + hard).assign(set=key).to_csv(
                out / f"{key}_negative_decisions.csv", index=False)
            print(f"{key} negatives: {len(negatives) + len(hard)} pairs, {time.time() - started:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()

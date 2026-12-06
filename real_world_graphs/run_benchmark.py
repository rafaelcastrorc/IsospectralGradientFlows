"""Run the shared comparison on real-world pairs: polymers (OPC) and NCI molecules.

Positive pairs: every method of graph_matching.methods, with the existing trained
weights (no retraining and no setting chosen on these pairs), clean and with B-side
edge-swap noise from graph_matching.noise_benchmark.make_noisy_cases.
Negative pairs: the transfer sets' own negatives and the hard negatives of
build_hard_negatives.py; see decision() for what is measured on them.

    python real_world_graphs/run_benchmark.py                 # everything
    python real_world_graphs/run_benchmark.py --limit 20      # smoke test
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from graph_matching.methods import (  # noqa: E402
    FIXED_FLOWS, NONLEARNED_METHODS, REFERENCE_MODELS, certify_non_isomorphic, evaluate_baselines,
)
from graph_matching.models.flows import FixedFlow  # noqa: E402
from graph_matching.noise_benchmark import label_noisy_rows, make_noisy_cases  # noqa: E402
from graph_matching.weight_rounds import load_latest_rounds  # noqa: E402
from rwg.data import hard_negative_cases, transfer_cases  # noqa: E402
from rwg.invariants import cospectral, same_degree_sequence, wl_equivalent  # noqa: E402

DATASETS = {"reference": "9624d142d7f6d6f3f1ba5aff", "hard_families": "9acf8ebd677608dde3fd9517"}
SETTINGS = dict(recovery_method="hungarian", sinkhorn_temperature=0.1, sinkhorn_iterations=50,
                batch_size=16)
ANCHOR_STATES = 32
NOISE_SEED = 20261205
CLEAN_METHODS = [m for m in NONLEARNED_METHODS if m != "klus_sahai_4096"]
NOISE_METHODS = ["spectral_any_spectra", "spectral_scores", "grampa", "faq_uniform", "faq_spectral"]


def load_models(weights, device):
    models = {}
    for key in weights:
        loaded, _, missing = load_latest_rounds(REFERENCE_MODELS, HERE.parent / "trained_weights",
                                                DATASETS[key], seed=0, device=device)
        prefix = "" if key == "reference" else "hf_"
        models.update({prefix + name: model for name, model in loaded.items()})
        if missing:
            print(f"{key}: no weights for {missing}")
    for name, flow in FIXED_FLOWS.items():
        models[name] = FixedFlow(steps=flow.steps, step_size=flow.step_size,
                                 penalty=flow.penalty).to(device).eval().requires_grad_(False)
    return models


def run_baselines(models, names, cases, device):
    """evaluate_baselines, with hard-families models allowed under their prefixed names."""
    rows = evaluate_baselines(models, names, cases, device=device, seed=0,
                              anchor_states=ANCHOR_STATES, settings=SETTINGS)
    # evaluate_baselines only runs the anchor search for names in REFERENCE_MODELS.
    from graph_matching.methods import evaluate_network_anchor_search
    extra = [evaluate_network_anchor_search(model, cases, name=name, anchor_states=ANCHOR_STATES)
             for name, model in models.items()
             if name.startswith("hf_") and REFERENCE_MODELS[name[3:]].anchor_search]
    return pd.concat([rows, *extra], ignore_index=True)


def decision(cases):
    """What each test answers on non-isomorphic pairs.

    A matching method only says "isomorphic" with a verified permutation, so it can never
    accept a non-isomorphic pair: its decision accuracy on negatives is 100% by
    construction, and its isomorphic-pair accuracy is the whole story. The tests that can
    be fooled are the cheap invariants used to screen pairs before matching: degree
    sequence, 1-WL color histogram, and adjacency spectrum (the `spectral` method's own
    check). Exact methods (nauty, bliss) certify every negative; their time is recorded.
    """
    rows = []
    for case in cases:
        A, B = case["A_raw"], case["B_raw"]
        rows.append(dict(case_id=case["case_id"], family=case["family"], n=case["n"],
                         tier=case["name"].split("-")[0] if case["name"].split("-")[0] in ("wl", "degree")
                         else "transfer_negative",
                         degree_rejects=not same_degree_sequence(A, B),
                         wl_rejects=not wl_equivalent(A, B),
                         spectrum_rejects=not cospectral(A, B)))
    table = pd.DataFrame(rows)
    certificates = certify_non_isomorphic(["nauty", "bliss"], cases)
    seconds = certificates.pivot_table(index="case_id", columns="method", values="seconds")
    return table.merge(seconds.add_suffix("_seconds").reset_index(), on="case_id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=["polymer", "nci"])
    parser.add_argument("--weights", nargs="+", default=["reference", "hard_families"])
    parser.add_argument("--noise", nargs="*", default=["1 swap", "2%", "5%", "10%"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip", nargs="*", default=[], help="parts to skip: clean noise negatives")
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = load_models(args.weights, device)
    print(f"device {device}; models {sorted(models)}", flush=True)

    for key in args.sets:
        cases = transfer_cases(key)
        positives = [c for c in cases if c["P"] is not None][:args.limit]
        negatives = [c for c in cases if c["P"] is None][:args.limit]
        started = time.time()
        if "clean" not in args.skip:
            rows = run_baselines(models, CLEAN_METHODS, positives, device).assign(set=key, level="clean")
            rows.to_csv(out / f"{key}_clean_rows.csv.gz", index=False)
            print(f"{key} clean: {len(rows)} rows, {time.time() - started:.0f}s", flush=True)
        if "noise" not in args.skip and args.noise:
            frames = []
            for level in args.noise:
                noisy = make_noisy_cases(positives, level, 0, NOISE_SEED)
                rows = run_baselines(models, NOISE_METHODS, noisy, device)
                frames.append(label_noisy_rows(rows, noisy, key, level, 0).assign(set=key, level=level))
                print(f"{key} {level}: {time.time() - started:.0f}s", flush=True)
            pd.concat(frames, ignore_index=True).to_csv(out / f"{key}_noise_rows.csv.gz", index=False)
        if "negatives" not in args.skip:
            hard = hard_negative_cases(key)
            if args.limit:
                hard = hard[:args.limit]
            decision(negatives + hard).assign(set=key).to_csv(out / f"{key}_negative_decisions.csv",
                                                              index=False)
            print(f"{key} negatives: {len(negatives) + len(hard)} pairs, {time.time() - started:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()

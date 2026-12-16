"""PIR on main's external (859 frozen pairs) and molecular (noisy NCI and polymer, draw 0)
panels, scored with main's result_row, so its rows compare with Rafael's comparison CSVs.

Usage: python pir_main_panels.py [external|molecular|check] [workers]
`check` runs faq_convex on NGAB erdos-renyi and on NCI at one swap, to compare with
external.csv and molecular.csv before trusting the PIR numbers.
"""
import os
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import importlib.util
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

MAIN = Path("D:/Project/Git/P1-anchor-flow")
PIR_FILE = Path("D:/Project/Git/P1-new-main/src/graph_matching/solvers/proximal_ir.py")
OUT = Path("D:/Project/integration_run/pir_main_panels")
DATA = Path("D:/Project/integration_run/data_anchor_flow")
sys.path.insert(0, str(MAIN / "src"))

import numpy as np
import pandas as pd


def pir_module():
    spec = importlib.util.spec_from_file_location("graph_matching.solvers.proximal_ir", PIR_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def solve(job):
    name, a, b = job
    started = time.time()
    if name == "pir":
        P = pir_module().pir_match(a, b)
    else:
        from graph_matching.benchmarks.methods import NONLEARNED_METHODS
        P = NONLEARNED_METHODS[name].solve(a, b)
    return P, time.time() - started


def external_cases(conditions=None):
    from graph_matching.data.alignment import external_pairs
    for case in external_pairs(MAIN / "datasets/external_pairs.npz", conditions=conditions):
        yield dict(case, unique=True)


def molecular_cases(keys=("nci", "polymer"), levels=None):
    from graph_matching.benchmarks import real_world
    from graph_matching.benchmarks.noise_benchmark import make_noisy_cases
    from graph_matching.benchmarks.noise_inputs import spectral_radius
    from graph_matching.data.datasets import read_pair_set
    for key in keys:
        name = real_world.PAIR_SETS[key]
        target = DATA / f"transfer_pairs/{name}/pairs.pkl"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(MAIN / "datasets" / "transfer_pairs.zip") as z:
                target.write_bytes(z.read(f"gi_experiments/transfer_pairs/{name}/pairs.pkl"))
        positives = [c for c in read_pair_set(target, name).cases if c["P"] is not None]
        for level in levels or real_world.LEVELS:
            for case in make_noisy_cases(positives, level, 0, real_world.SEED, spectral_radius):
                yield dict(case, case_set=key, level=level)


def run(method, cases, workers, label):
    from graph_matching.benchmarks.evaluation import result_row
    cases = list(cases)
    jobs = [(method, c["A_raw"], c["B_raw"]) for c in cases]
    started = time.time()
    rows = []
    with Pool(workers) as pool:
        for k, (case, (P, seconds)) in enumerate(zip(cases, pool.imap(solve, jobs, chunksize=1))):
            row = result_row(case, method, 0, P)
            row.update(seconds=seconds, case_set=case.get("case_set"), level=case.get("level"),
                       condition=case.get("family"))
            rows.append(row)
            if (k + 1) % 50 == 0:
                print(f"{label} {method}: {k + 1}/{len(cases)} pairs, {time.time() - started:.0f} s",
                      flush=True)
    frame = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT / f"{label}_{method}.csv.gz", index=False)
    return frame


if __name__ == "__main__":
    task = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if task == "check":
        ext = run("faq_convex", external_cases(["NGAB erdos-renyi"]), workers, "check_external")
        print("CHECK external faq_convex NGAB erdos-renyi VA",
              100 * ext.vertex_accuracy.mean(), flush=True)
        mol = run("faq_convex", molecular_cases(("nci",), ("1 swap",)), workers, "check_molecular")
        print("CHECK molecular faq_convex nci 1 swap exact", 100 * mol.correct.mean(), flush=True)
    elif task == "external":
        ext = run("pir", external_cases(), workers, "external")
        print(100 * ext.groupby("condition").vertex_accuracy.mean())
        print("EXTERNAL VA mean over conditions",
              100 * ext.groupby("condition").vertex_accuracy.mean().mean(), flush=True)
    elif task == "molecular":
        mol = run("pir", molecular_cases(), workers, "molecular")
        print(100 * mol.groupby(["case_set", "level"]).correct.mean())
        print("MOLECULAR exact mean over conditions",
              100 * mol.groupby(["case_set", "level"]).correct.mean().mean(), flush=True)
    print("DONE", task, flush=True)

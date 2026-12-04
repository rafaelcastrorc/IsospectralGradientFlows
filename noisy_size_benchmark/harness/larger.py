"""Evaluation pairs at 96, 128 and 256 vertices with the template generators, seeds and per-family counts."""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

import template

SIZES = (96, 128, 256)
PATH = ROOT / "data/larger_test_cases.pkl"


def build(ns, sizes=SIZES, per_family=64):
    """Template build_graph_pools (test split only, seed 1701) and make_evaluation_cases (test seed 4901)."""
    pools = ns["build_graph_pools"](train_sizes=(), test_sizes=sizes, test_per_family=per_family, seed=1701)
    return dict(test_cases=ns["make_evaluation_cases"](pools["test"], seed=4901), manifest=pools["manifest"])


def evaluation_cases(split):
    """Cases for 'validation' or 'test' (reference data) or 'larger' (this module's saved pairs)."""
    if split == "larger":
        return pickle.load(open(PATH, "rb"))["test_cases"]
    data = template.load_data()
    return data["validation_cases" if split == "validation" else "test_cases"]


if __name__ == "__main__":
    ns = template.load()
    data = build(ns)
    PATH.parent.mkdir(exist_ok=True)
    pickle.dump(data, open(PATH, "wb"))
    print(f"wrote {PATH}: {len(data['test_cases'])} pairs")
    print(data["manifest"]["split_counts"], data["manifest"]["truncations"], data["manifest"]["exclusions"])

"""Build degree-matched and 1-WL-equivalent negatives for the polymer and NCI pair sets.

For every isomorphic pair of the two transfer sets, its graph A is the base. The script
tries to build one "degree" partner and one "wl" partner (see rwg/hard_negatives.py),
verifies each, and writes data/hard_negatives.json.gz plus a per-graph symmetry table.

    python real_world_graphs/build_hard_negatives.py
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rwg.data import HERE, edge_list, save_hard_negatives, transfer_cases  # noqa: E402
from rwg.hard_negatives import degree_partner, partner_record, wl_partner  # noqa: E402
from rwg.invariants import graph_id, symmetry_stats  # noqa: E402

SEED = 20261205


def main():
    started = time.time()
    records, stats = [], []
    for key in ("polymer", "nci"):
        cases = transfer_cases(key)
        positives = [case for case in cases if case["P"] is not None]
        for index, base in enumerate(positives):
            raw = base["A_raw"]
            stats.append(dict(set=key, case_id=base["case_id"], graph_id=base["graph_id"],
                              family=base["family"], **symmetry_stats(raw)))
            rng = np.random.default_rng([SEED, index, 0 if key == "polymer" else 1])
            for tier, build in (("wl", wl_partner), ("degree", degree_partner)):
                partner = build(raw, rng)
                if partner is None:
                    continue
                flags = partner_record(raw, partner)
                assert flags["same_degree_sequence"] and flags["edges_equal"]
                assert flags["wl_equivalent"] == (tier == "wl")
                records.append(dict(set=key, tier=tier, base_case_id=base["case_id"],
                                    case_id=f"{key}-{tier}-{base['case_id']}", n=base["n"],
                                    other_graph_id=graph_id(partner), partner_edges=edge_list(partner),
                                    **flags))
            if index % 25 == 24:
                print(f"{key}: {index + 1}/{len(positives)} bases, {len(records)} negatives, "
                      f"{time.time() - started:.0f}s", flush=True)
    provenance = dict(
        seed=SEED, bases="graph A of every isomorphic pair of polymer_chain_pairs and nci_molecule_pairs",
        tiers=dict(degree="connected, same degree sequence, 1-WL distinguishes it from the base",
                   wl="connected, 1-WL equivalent to the base (color-respecting edge swaps)"),
        checks="non-isomorphic by canonical certificate; tier checked by 1-WL on the disjoint union",
        role="evaluation only; never used for training or validation")
    save_hard_negatives(records, provenance)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(stats).to_csv(out / "graph_symmetry.csv", index=False)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "partner_edges"} for r in records])
    table.to_csv(out / "hard_negatives_summary.csv", index=False)
    print(table.groupby(["set", "tier"]).agg(pairs=("case_id", "size"), cospectral=("cospectral", "mean"),
                                             median_n=("n", "median")))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()

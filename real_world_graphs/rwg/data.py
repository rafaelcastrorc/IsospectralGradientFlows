"""Load the transfer pair sets and the hard negatives in the shared pair format.

The transfer pair sets (polymer chains from Ronghan's OPC conversion, NCI molecules)
come from `gi_transfer_pairs.zip` at the repository root. The hard negatives are
stored compactly, as edge lists of the partner graphs, in `data/hard_negatives.json.gz`;
`hard_negative_cases` rebuilds full pairs from them with fixed seeds.
"""
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
TRANSFER_ZIP = REPO / "gi_transfer_pairs.zip"
TRANSFER_DIR = REPO / "runs" / "transfer_pairs_extracted"
HARD_NEGATIVES = HERE / "data" / "hard_negatives.json.gz"
SETS = {"polymer": "polymer_chain_pairs", "nci": "nci_molecule_pairs",
        "larger_hard": "larger_hard_graphs_and_molecules"}


def transfer_cases(key):
    """Cases of one transfer pair set: "polymer", "nci" or "larger_hard"."""
    path = TRANSFER_DIR / "gi_experiments" / "transfer_pairs" / SETS[key] / "pairs.pkl"
    if not path.is_file():
        if not TRANSFER_ZIP.is_file():
            raise FileNotFoundError(f"{TRANSFER_ZIP} is missing; check out feature/package-and-graph-matching-methods.")
        with zipfile.ZipFile(TRANSFER_ZIP) as archive:
            archive.extractall(TRANSFER_DIR)
    with path.open("rb") as handle:
        return pickle.load(handle)["cases"]


def normalize(raw):
    radius = float(np.max(np.abs(np.linalg.eigvalsh(np.asarray(raw, np.float64)))))
    return (raw / radius).astype(np.float32)


def _haar(n, rng):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return (q * np.where(np.diag(r) < 0, -1.0, 1.0)[None, :]).astype(np.float32)


def _seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def make_negative_case(base, partner_raw, *, case_id, tier, other_graph_id):
    """A non-isomorphic pair: A is the base graph, B a random relabeling of the partner."""
    n = len(partner_raw)
    rng = np.random.default_rng(_seed(case_id))
    order = rng.permutation(n)
    B_raw = partner_raw[np.ix_(order, order)].astype(np.float32)
    A_raw = base["A_raw"].astype(np.float32)
    return dict(case_id=case_id, family=base["family"], name=f"{tier}-{base['name']}", n=n,
                unique=False, graph_id=base["graph_id"], other_graph_id=other_graph_id,
                A=normalize(A_raw), B=normalize(B_raw), A_raw=A_raw, B_raw=B_raw, P=None,
                T0=_haar(n, rng))


def edge_list(raw):
    rows, cols = np.nonzero(np.triu(raw, 1))
    return np.stack([rows, cols], 1).tolist()


def from_edge_list(n, edges):
    raw = np.zeros((n, n), dtype=np.float32)
    for a, b in edges:
        raw[a, b] = raw[b, a] = 1
    return raw


def save_hard_negatives(records, provenance, path=HARD_NEGATIVES):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(dict(provenance=provenance, records=records), handle)


def hard_negative_records(path=HARD_NEGATIVES):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def hard_negative_cases(key, tier=None, path=HARD_NEGATIVES):
    """Full pairs of the stored hard negatives of one transfer set (and one tier)."""
    bases = {case["case_id"]: case for case in transfer_cases(key)}
    cases = []
    for record in hard_negative_records(path)["records"]:
        if record["set"] != key or (tier and record["tier"] != tier):
            continue
        base = bases[record["base_case_id"]]
        partner = from_edge_list(base["n"], record["partner_edges"])
        cases.append(make_negative_case(base, partner, case_id=record["case_id"],
                                        tier=record["tier"], other_graph_id=record["other_graph_id"]))
    return cases

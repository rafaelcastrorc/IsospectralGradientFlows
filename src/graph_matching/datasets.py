"""Saved datasets and pair sets.

A dataset (`data.pkl`) holds the training graph pools and the frozen validation and
test pairs. Its identity binds the checkpoints trained on it.

A pair set holds frozen evaluation pairs only. Pair sets test transfer to graphs that
no model trains on, and they may contain non-isomorphic pairs: those have no planted
permutation (`P` is None).
"""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from .identity import _data_fingerprint
from .permutations import verify_permutation

_PAIR_ARRAYS = ("A", "B", "A_raw", "B_raw", "P", "T0")
_PAIR_FIELDS = ("case_id", "family", "name", "n", "unique", "graph_id", "other_graph_id")


def read_saved_dataset(path, expected_id):
    """Load an existing trusted dataset and verify its persisted identity and contents.

    Args:
        path: The dataset's `data.pkl`.
        expected_id: Prefix the saved dataset identity must start with, or None to accept
            any identity.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing: {path}. Check its input path in Section 7.1.")
    with path.open("rb") as handle:
        data = pickle.load(handle)
    saved_id = data.get("dataset_id")
    if not isinstance(saved_id, str) or not saved_id:
        raise ValueError(f"Missing dataset identity in {path}.")
    if expected_id is not None and not saved_id.startswith(expected_id):
        raise ValueError(f"Unexpected dataset identity in {path}.")
    actual = _data_fingerprint(data["pools"]["train"],
                               data["validation_cases"] + data["test_cases"])
    if actual != data["fingerprint"]:
        raise ValueError(f"Saved dataset contents have changed: {path}")
    return data


def pair_set_fingerprint(cases):
    """Hash every field of every pair, in order; a missing planted permutation hashes as None."""
    digest = hashlib.sha256()
    for case in cases:
        digest.update(json.dumps([case[key] for key in _PAIR_FIELDS]).encode())
        for key in _PAIR_ARRAYS:
            value = case[key]
            if value is None:
                digest.update(f"{key}:None".encode())
                continue
            array = np.ascontiguousarray(value)
            digest.update(f"{key}:{array.shape}:{array.dtype}".encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def check_pair(case):
    """Reject a pair whose fields disagree with each other.

    An isomorphic pair needs a planted permutation that matches its graphs; a
    non-isomorphic pair has none and different graph identities.
    """
    if set(case) != {*_PAIR_FIELDS, *_PAIR_ARRAYS}:
        raise ValueError(f"Pair {case.get('case_id')} has fields {sorted(case)}.")
    n = case["n"]
    for key in ("A", "B", "A_raw", "B_raw", "T0"):
        if np.shape(case[key]) != (n, n) or not np.isfinite(case[key]).all():
            raise ValueError(f"Pair {case['case_id']}: invalid {key}.")
    if case["P"] is None:
        if case["graph_id"] == case["other_graph_id"] or case["unique"]:
            raise ValueError(f"Non-isomorphic pair {case['case_id']} repeats one graph.")
    elif (case["graph_id"] != case["other_graph_id"]
          or not verify_permutation(case["A_raw"], case["B_raw"], case["P"])):
        raise ValueError(f"Isomorphic pair {case['case_id']}: the planted permutation fails.")


def write_pair_set(path, name, cases, provenance):
    """Save a frozen pair set; an existing file must hold exactly the same pairs.

    Args:
        path: Destination `pairs.pkl`.
        name: Identifier of the pair set.
        cases: Pairs with the fields that `check_pair` requires.
        provenance: JSON-serializable record of the sources and construction.
    """
    for case in cases:
        check_pair(case)
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Pair identifiers must be distinct.")
    payload = dict(pair_set=name, cases=list(cases), fingerprint=pair_set_fingerprint(cases),
                   provenance=json.loads(json.dumps(provenance)))
    path = Path(path)
    if path.is_file():
        if read_pair_set(path, name)["fingerprint"] != payload["fingerprint"]:
            raise FileExistsError(f"A different pair set already exists at {path}.")
        return payload
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    return payload


def read_pair_set(path, name):
    """Load a trusted pair set and verify its name and contents.

    Args:
        path: The pair set's `pairs.pkl`.
        name: Identifier the pair set must have.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pair set missing: {path}. Check its input path in Section 7.1.")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("pair_set") != name:
        raise ValueError(f"Expected pair set {name} in {path}.")
    if pair_set_fingerprint(payload["cases"]) != payload["fingerprint"]:
        raise ValueError(f"Saved pair set contents have changed: {path}")
    return payload

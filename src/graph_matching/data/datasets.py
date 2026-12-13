"""Saved datasets and pair sets.

A dataset (`data.pkl`) holds the training graph pools and the frozen validation and
test pairs. Its identity binds the checkpoints trained on it.

A pair set holds frozen evaluation pairs only. Pair sets test transfer to graphs that
no model trains on, and they may contain non-isomorphic pairs: those have no planted
permutation (`P` is None).
"""
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
import gzip
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from ..identity import _data_fingerprint
from .permutations import verify_permutation

_PAIR_ARRAYS = ("A", "B", "A_raw", "B_raw", "P", "T0")
_PAIR_FIELDS = ("case_id", "family", "name", "n", "unique", "graph_id", "other_graph_id")


class FrozenDataset(str, Enum):
    """The frozen datasets that the repository's trained weights and stored results use.

    Each member is the dataset's identifier: the first 24 characters of the dataset identity
    saved in its `data.pkl`, which names its folders. A member is a string, so it is passed
    wherever a dataset identifier is expected, such as `load_latest_rounds`.

    Attributes:
        archive: ZIP filename stem under datasets/.
        legacy_archive: Former stem used for existing uploads and restore markers.
    """

    REFERENCE = ("9624d142d7f6d6f3f1ba5aff", "reference", "gi_experiments")
    HARD_FAMILIES = ("9acf8ebd677608dde3fd9517", "hard_families", "gi_experiments_hard_families")

    def __new__(cls, dataset_id, archive, legacy_archive):
        member = str.__new__(cls, dataset_id)
        member._value_ = dataset_id
        member.archive = archive
        member.legacy_archive = legacy_archive
        return member

    # The identifier, not "FrozenDataset.REFERENCE", in paths, messages and f-strings.
    __str__ = str.__str__
    __format__ = str.__format__


def dataset_input(roots, stem, explicit=None):
    """Resolve an uploaded or repository ZIP. None leaves extracted and legacy discovery to the runtime."""
    if explicit is not None:
        return explicit
    filename = f"{stem}.zip"
    roots = [Path(root) for root in roots]
    nested = {root / "datasets" / filename for root in roots}
    flat = {root / filename for root in roots}
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        for path in kaggle.rglob(filename):
            (nested if path.parent.name == "datasets" else flat).add(path)
    for paths in (nested, flat):
        found = {path.resolve() for path in paths if path.is_file()}
        if len(found) > 1:
            raise ValueError(f"Multiple copies of {filename}. Set its input path in Section 7.1.")
        if found:
            return found.pop()
    return None


@dataclass(frozen=True)
class PairSet:
    """A frozen set of evaluation pairs.

    Attributes:
        name: Identifier of the pair set, e.g. "nci_molecule_pairs".
        cases: Pairs with the fields that `check_pair` requires.
        fingerprint: `pair_set_fingerprint` of the cases.
        provenance: Record of the sources and how the pairs were built.
    """

    name: str
    cases: list
    fingerprint: str
    provenance: dict


def read_saved_dataset(path, expected_id):
    """Load an existing trusted dataset and verify its persisted identity and contents.

    Args:
        path: The dataset's `data.pkl`.
        expected_id: Prefix the saved dataset identity must start with, or None to accept
            any identity.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset missing: {path}. Check REFERENCE_INPUT or CUSTOM_DATA_INPUT.")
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
    """Hash every field of every pair, in order; a missing planted permutation hashes as None.

    This follows the record hashing of `identity._data_fingerprint`, which cannot hash
    a missing permutation. That function is part of the trainer's identity, so changing
    it to share this code would start new training runs instead of resuming them.
    """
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

    Args:
        case: One pair, with the fields of `_PAIR_FIELDS` and the arrays of `_PAIR_ARRAYS`.
    """
    if set(case) != {*_PAIR_FIELDS, *_PAIR_ARRAYS}:
        raise ValueError(f"Pair {case.get('case_id')} has fields {sorted(case)}.")
    n = case["n"]
    for key in ("A", "B", "A_raw", "B_raw", "T0"):
        if np.shape(case[key]) != (n, n) or not np.isfinite(case[key]).all():
            raise ValueError(f"Pair {case['case_id']}: invalid {key}.")
    if case["P"] is None:
        if case["graph_id"] == case["other_graph_id"] or case["unique"]:
            raise ValueError(f"Non-isomorphic pair {case['case_id']} must have two different "
                             "graph IDs and unique=False.")
    elif (case["graph_id"] != case["other_graph_id"]
          or not verify_permutation(case["A_raw"], case["B_raw"], case["P"])):
        raise ValueError(f"Isomorphic pair {case['case_id']}: the planted permutation fails.")


def write_pair_set(path, name, cases, provenance):
    """Save a frozen pair set; an existing file must hold exactly the same pairs.

    The file stores the fields of `PairSet` as a dict, with the name under "pair_set". A path
    ending in ".gz" is compressed with gzip, with a fixed time so identical pairs give
    identical files.

    Args:
        path: Destination `pairs.pkl` or `pairs.pkl.gz`.
        name: Identifier of the pair set.
        cases: Pairs with the fields that `check_pair` requires.
        provenance: JSON-serializable record of the sources and construction.

    Returns:
        The saved `PairSet`.
    """
    for case in cases:
        check_pair(case)
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Pair identifiers must be distinct.")
    pair_set = PairSet(name, list(cases), pair_set_fingerprint(cases),
                       json.loads(json.dumps(provenance)))
    path = Path(path)
    if path.is_file():
        if read_pair_set(path, name).fingerprint != pair_set.fingerprint:
            raise FileExistsError(f"A different pair set already exists at {path}.")
        return pair_set
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = dict(pair_set=name, cases=pair_set.cases, fingerprint=pair_set.fingerprint,
                   provenance=pair_set.provenance)
    with temporary.open("wb") as raw, (
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
            if path.suffix == ".gz" else nullcontext(raw)) as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    return pair_set


def read_pair_set(path, name):
    """Load a trusted pair set and verify its name and contents.

    Args:
        path: The pair set's `pairs.pkl`, or `pairs.pkl.gz` written compressed.
        name: Identifier the pair set must have.

    Returns:
        The `PairSet`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pair set missing: {path}. Check TRANSFER_INPUT.")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("pair_set") != name:
        raise ValueError(f"Expected pair set {name} in {path}.")
    if pair_set_fingerprint(payload["cases"]) != payload["fingerprint"]:
        raise ValueError(f"Saved pair set contents have changed: {path}")
    return PairSet(name, payload["cases"], payload["fingerprint"], payload["provenance"])

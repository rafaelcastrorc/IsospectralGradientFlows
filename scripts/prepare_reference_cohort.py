"""Expose the immutable original cohort through the integrated data interface.

This is a format conversion, not graph generation, training, or evaluation.
The original graph arrays, frozen permutations, starts, and order are retained.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import tempfile
import zipfile

from _bootstrap import ROOT, extended
from gi_methods import _reference as ref
from gi_methods.datasets import pair_fingerprint, signed_case


ARCHIVE_SHA256 = "1585c0b5d79418ec272e3ce93544fcc96b93e95672f2fbf5e2a0454220fc1d1d"
MEMBER = "gi_experiments/datasets/9624d142d7f6d6f3f1ba5aff/data.pkl"
MEMBER_SHA256 = "2eab78aad9cf3266aa61d4237d2cad5cfce59619f22c0ca23b2f21dbcc62dd4f"
DATASET_ID = "9624d142d7f6d6f3f1ba5aff4eca50dd7c8da8c77eac182426960c5f3da30d3a"
FULL_FINGERPRINT = "da539acedd2f3bdf69c690f48aa0503b62d0f377d804c27ddcfbbea2ebbddb2e"
EXPECTED_COUNTS = {"training_bases": 6428, "validation_pairs": 276, "test_pairs": 1302}


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _check_existing(folder, expected):
    """Accept an unchanged completed conversion, including across pickle versions."""
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise FileExistsError("Destination already exists without a complete manifest; choose a new path.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise FileExistsError(f"Frozen reference cohort identity differs: {key}.")
    if set(manifest.get("artifacts", {})) != {"train_validation.pkl", "heldout.pkl"}:
        raise ValueError("Reference manifest must identify exactly the two cohort artifacts.")
    bundles = {}
    for name, digest in manifest["artifacts"].items():
        payload = (folder / name).read_bytes()
        if _sha256(payload) != digest:
            raise ValueError(f"Frozen reference artifact checksum mismatch: {name}.")
        bundles[name] = pickle.loads(payload)
    training, heldout = bundles["train_validation.pkl"], bundles["heldout.pkl"]
    if any(b.get("dataset_id") != DATASET_ID or b.get("cohort") != "original_reference"
           for b in bundles.values()):
        raise ValueError("Frozen reference artifact identity mismatch.")
    train, validation, test = training["train_mixed"], training["validation_cases"], heldout["test_cases"]
    counts = dict(training_bases=sum(map(len, train.values())),
                  validation_pairs=len(validation), test_pairs=len(test))
    if counts != EXPECTED_COUNTS:
        raise ValueError("Frozen reference artifact counts differ.")
    if ref._data_fingerprint(train, validation) != expected["train_fingerprints"]["mixed"]:
        raise ValueError("Frozen training/validation fingerprint mismatch.")
    if ref._data_fingerprint(train, validation + test) != FULL_FINGERPRINT:
        raise ValueError("Frozen full-cohort fingerprint mismatch.")
    return manifest


def prepare_reference_cohort(archive, destination):
    archive, destination = Path(archive), Path(destination)
    archive_bytes = archive.read_bytes()
    if _sha256(archive_bytes) != ARCHIVE_SHA256:
        raise ValueError("The original gi_experiments.zip checksum differs from the pinned reference.")
    with zipfile.ZipFile(archive) as bundle:
        if bundle.namelist().count(MEMBER) != 1:
            raise ValueError("The reference archive must contain the pinned dataset exactly once.")
        payload = bundle.read(MEMBER)
    if _sha256(payload) != MEMBER_SHA256:
        raise ValueError("The pinned original dataset member checksum differs.")
    # Only deserialize after both immutable source checks have succeeded.
    original = pickle.loads(payload)
    if original.get("dataset_id") != DATASET_ID or original.get("fingerprint") != FULL_FINGERPRINT:
        raise ValueError("The original dataset identity differs from the completed optimized runs.")
    train = original["pools"]["train"]
    validation, test = original["validation_cases"], original["test_cases"]
    counts = dict(training_bases=sum(map(len, train.values())),
                  validation_pairs=len(validation), test_pairs=len(test))
    if sorted(train) != [16, 24, 32, 48] or counts != EXPECTED_COUNTS:
        raise ValueError("The original cohort sizes differ from the pinned reference.")
    if ref._data_fingerprint(train, validation + test) != FULL_FINGERPRINT:
        raise ValueError("The original full-cohort fingerprint did not verify.")
    identity = dict(
        schema_version=1,
        cohort="original_reference",
        dataset_id=DATASET_ID,
        source_archive="gi_experiments.zip",
        source_archive_sha256=ARCHIVE_SHA256,
        source_member=MEMBER,
        source_member_sha256=MEMBER_SHA256,
        source_fingerprint=FULL_FINGERPRINT,
        counts=counts,
        train_sizes=sorted(train),
        train_fingerprints={"mixed": ref._data_fingerprint(train, validation)},
        pair_fingerprints={
            "validation": pair_fingerprint([signed_case(c) for c in validation]),
            "test": pair_fingerprint([signed_case(c) for c in test]),
        },
        train_mixed_policy="Compatibility field: original pools['train'] only; no extra graphs or mixing.",
        conversion_policy="Preserve all original arrays, case identities, frozen starts, permutations, and order.",
    )
    if destination.exists():
        return _check_existing(destination, identity)
    bundles = {
        "train_validation.pkl": dict(schema_version=1, cohort="original_reference", dataset_id=DATASET_ID,
                                     train_mixed=train, validation_cases=validation),
        "heldout.pkl": dict(schema_version=1, cohort="original_reference", dataset_id=DATASET_ID,
                            test_cases=test),
    }
    payloads = {name: pickle.dumps(value, protocol=5) for name, value in bundles.items()}
    manifest = dict(identity, artifacts={name: _sha256(value) for name, value in payloads.items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish the complete directory at once; an interrupted conversion leaves
    # no partially prepared destination for another run to consume.
    with tempfile.TemporaryDirectory(prefix=destination.name + ".preparing-", dir=destination.parent) as staging:
        staging = Path(staging)
        for name, contents in payloads.items():
            (staging / name).write_bytes(contents)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if destination.exists():
            raise FileExistsError("The destination appeared during conversion; it was not overwritten.")
        staging.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=ROOT / "gi_experiments.zip")
    parser.add_argument("--output", default=ROOT / "data/reference")
    args = parser.parse_args()
    manifest = prepare_reference_cohort(extended(args.archive), extended(args.output))
    print(json.dumps(dict(status="verified", output=str(extended(args.output)),
                          cohort=manifest["cohort"], dataset_id=manifest["dataset_id"],
                          counts=manifest["counts"]), indent=2))


if __name__ == "__main__":
    main()

"""Baseline benchmark results stored in the repository, evaluated once and loaded by everyone.

The results of one benchmark on one frozen dataset live in
`<root>/<dataset id prefix>/<benchmark>/`: `pairs.csv.gz` with what describes each pair,
`pair_results.csv.gz` with every method's results on it, the exact methods' certificates
on non-isomorphic pairs (`non_isomorphic_results.csv.gz`) when the benchmark has them, and
`comparison.json`. A pair's description is stored once rather than on each method's row,
which keeps the files a third of the size. The record holds the identity of everything the
rows depend on, part by part (pairs, settings, method and model code, trained weights),
and the runtime that produced them. Loading compares every part with the current one and
refuses results that no longer match, naming the parts that changed.
"""
import json
from pathlib import Path
import shutil

import pandas as pd

PAIRS = "pairs.csv.gz"
PAIR_RESULTS = "pair_results.csv.gz"
CERTIFICATES = "non_isomorphic_results.csv.gz"
RECORD = "comparison.json"


class StaleBenchmarkResults(RuntimeError):
    """Stored results that are missing or no longer match the current identity.

    Attributes:
        folder: Folder of the stored results.
        changed: Identity parts that differ; empty when no results are stored.
    """

    def __init__(self, folder, changed):
        self.folder, self.changed = Path(folder), list(changed)
        if self.changed:
            message = f"Stored results in {self.folder} no longer match: {', '.join(self.changed)}."
        else:
            message = f"No stored results in {self.folder}."
        super().__init__(message)


def results_folder(root, dataset_id, benchmark):
    """Folder of one benchmark's stored results on one dataset.

    Args:
        root: The repository's `benchmark_results` folder.
        dataset_id: Full identifier of the frozen dataset.
        benchmark: Name of the benchmark, such as "validation" or "noise_test".
    """
    return Path(root) / dataset_id[:24] / benchmark


def _plain(value):
    """`value` as it reads back from JSON, so tuples and lists compare equal."""
    return json.loads(json.dumps(value))


def changed_parts(stored, current):
    """Names of the identity parts that differ; a part that is a mapping lists its changed keys.

    Args:
        stored: Identity recorded with the stored results.
        current: Identity of the current code, weights, pairs and settings.
    """
    stored, current = _plain(stored), _plain(current)
    changed = []
    for part in sorted(stored.keys() | current.keys()):
        old, new = stored.get(part), current.get(part)
        if old == new:
            continue
        if isinstance(old, dict) and isinstance(new, dict):
            changed += [f"{part} ({key})" for key in sorted(old.keys() | new.keys())
                        if old.get(key) != new.get(key)]
        else:
            changed.append(part)
    return changed


def _split_pairs(rows):
    """Split per-pair rows into a table of pairs and a table of results that refer to them.

    The pair table holds `case_id` and every column whose value is the same on all rows of a
    pair; the results hold the other columns and `pair`, the pair's row in the pair table.

    Args:
        rows: Per-pair rows of every method, with a `case_id` column.
    """
    distinct = rows.groupby("case_id", sort=False).nunique(dropna=False)
    shared = [column for column in distinct.columns if (distinct[column] <= 1).all()]
    pairs = rows.drop_duplicates("case_id")[["case_id", *shared]].reset_index(drop=True)
    position = pd.Series(range(len(pairs)), index=pairs["case_id"])
    results = rows.drop(columns=["case_id", *shared]).reset_index(drop=True)
    results.insert(0, "pair", rows["case_id"].map(position).to_numpy())
    return pairs, results


def _join_pairs(pairs, results, columns):
    """Rows as `_split_pairs` received them, in the order of `columns`."""
    described = pairs.iloc[results["pair"].to_numpy()].reset_index(drop=True)
    return pd.concat([results.drop(columns="pair"), described], axis=1)[columns]


def store_results(folder, rows, identity, *, provenance, certificates=None):
    """Write one benchmark's rows with their identity, replacing earlier results.

    The files are written to a `.partial` folder that replaces the old one when complete, so
    an interrupted write never leaves a partly written results folder. The old folder is
    renamed aside before the new one takes its place and deleted afterwards.

    Args:
        folder: `results_folder` of the benchmark.
        rows: Per-pair rows of every baseline.
        identity: Identity parts the rows depend on; `load_results` compares them.
        provenance: Facts recorded but not compared, such as the runtime and the methods.
        certificates: Rows of the exact methods on non-isomorphic pairs, or None.
    """
    folder = Path(folder)
    staging = folder.with_name(f"{folder.name}.partial")
    replaced = folder.with_name(f"{folder.name}.replaced")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(replaced, ignore_errors=True)
    staging.mkdir(parents=True)
    # A fixed gzip time makes identical rows give identical files.
    compression = {"method": "gzip", "mtime": 0}
    pairs, results = _split_pairs(rows)
    pairs.to_csv(staging / PAIRS, index=False, compression=compression)
    results.to_csv(staging / PAIR_RESULTS, index=False, compression=compression)
    if certificates is not None:
        certificates.to_csv(staging / CERTIFICATES, index=False, compression=compression)
    record = {"identity": _plain(identity), "columns": list(rows.columns), **_plain(provenance)}
    (staging / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if folder.exists():
        folder.rename(replaced)
    staging.rename(folder)
    shutil.rmtree(replaced, ignore_errors=True)


def load_results(folder, identity):
    """Rows of stored results whose identity matches the current one.

    Args:
        folder: `results_folder` of the benchmark.
        identity: Current identity parts, as passed to `store_results`.

    Returns:
        The pair rows, the certificate rows or None, and the record.

    Raises:
        StaleBenchmarkResults: No results are stored, or a part of the identity changed.
    """
    folder = Path(folder)
    if not (folder / RECORD).is_file():
        raise StaleBenchmarkResults(folder, [])
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    changed = changed_parts(record["identity"], identity)
    if changed:
        raise StaleBenchmarkResults(folder, changed)
    return (*read_results(folder), record)


def is_stored_results(folder):
    """Whether `folder` holds stored benchmark results rather than a workspace comparison."""
    return (Path(folder) / PAIRS).is_file()


def read_results(folder):
    """The pair rows and certificate rows (or None) of stored results, without checking their
    identity, for showing a folder's results as they were stored.

    Args:
        folder: `results_folder` of the benchmark.
    """
    folder = Path(folder)
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    rows = _join_pairs(pd.read_csv(folder / PAIRS), pd.read_csv(folder / PAIR_RESULTS),
                       record["columns"])
    certificates = folder / CERTIFICATES
    return rows, pd.read_csv(certificates) if certificates.is_file() else None

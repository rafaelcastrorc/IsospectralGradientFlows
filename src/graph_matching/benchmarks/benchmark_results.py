"""Baseline benchmark results stored in the repository, evaluated once and loaded by everyone.

The results of one benchmark on one frozen dataset live in
`<root>/<dataset id prefix>/<benchmark>/`. `pairs.csv.gz` describes each pair once, and
`pairs.json` records the identity of the pairs. Each method has its own folder,
`<benchmark>/<method>/`, with its rows (`results.csv.gz`), which refer to the pairs by
their row in `pairs.csv.gz`, an exact method's certificates on non-isomorphic pairs
(`non_isomorphic_results.csv.gz`) when the benchmark has them, and `record.json`.

A method's record holds the identity of only what its own rows depend on besides the
pairs: its code, its model, the settings it reads and the seed. Adding, changing or
retraining one method therefore leaves every other method's stored rows valid. Loading
compares every part with the current one and refuses results that no longer match,
naming the methods and the parts that changed.
"""
import io
import json
from pathlib import Path
import shutil

import pandas as pd

PAIRS = "pairs.csv.gz"
PAIRS_RECORD = "pairs.json"
RESULTS = "results.csv.gz"
CERTIFICATES = "non_isomorphic_results.csv.gz"
RECORD = "record.json"

# Columns that describe a pair rather than a method's result on it. The noise benchmarks
# add the last six: the frozen pair a noisy copy came from, its edge swaps, its case set,
# noise level and copy.
PAIR_COLUMNS = ("case_id", "graph_id", "family", "n", "name", "source_case_id",
                "removed_edges", "added_edges", "case_set", "level", "draw")

# A fixed gzip time makes identical rows give identical files.
_COMPRESSION = {"method": "gzip", "mtime": 0}


class StaleBenchmarkResults(RuntimeError):
    """Stored results that are missing or no longer match the current identity.

    Attributes:
        folder: Folder of the benchmark's stored results.
        stale: For every method whose rows cannot be loaded, the identity parts that
            differ; an empty list when the method has no stored rows.
    """

    def __init__(self, folder, stale):
        self.folder, self.stale = Path(folder), dict(stale)
        missing = [name for name, changed in self.stale.items() if not changed]
        changed = [f"{name} ({', '.join(parts)})" for name, parts in self.stale.items() if parts]
        message = [f"Stored results in {self.folder}:"]
        if missing:
            message.append(f"no rows for {', '.join(missing)}.")
        if changed:
            message.append(f"no longer match for {'; '.join(changed)}.")
        super().__init__(" ".join(message))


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


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(_plain(value), indent=2) + "\n", encoding="utf-8")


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


def stale_methods(folder, pairs_identity, identities):
    """The methods whose stored rows cannot be loaded, with the identity parts that changed.

    Args:
        folder: `results_folder` of the benchmark.
        pairs_identity: Identity of the benchmark's pairs.
        identities: Current identity of each method's rows, keyed by method name.

    Returns:
        For each method with no stored rows, an empty list; for each method whose stored
        identity differs, the changed parts. A change of the pairs makes every method stale.
    """
    folder = Path(folder)
    if not (folder / PAIRS_RECORD).is_file():
        return {name: [] for name in identities}
    changed = [f"pairs ({part})" for part in
               changed_parts(_read_json(folder / PAIRS_RECORD)["identity"], pairs_identity)]
    if changed:
        return {name: changed for name in identities}
    stale = {}
    for name, identity in identities.items():
        record = folder / name / RECORD
        if not record.is_file():
            stale[name] = []
            continue
        changed = changed_parts(_read_json(record)["identity"], identity)
        if changed:
            stale[name] = changed
    return stale


def _pair_columns(rows):
    return [column for column in PAIR_COLUMNS if column in rows.columns]


def _replace_folder(folder, write):
    """Write a folder through a `.partial` copy that replaces the old folder when complete.

    An interrupted write never leaves a partly written folder; the old folder is renamed
    aside before the new one takes its place and deleted afterwards.
    """
    folder = Path(folder)
    staging = folder.with_name(f"{folder.name}.partial")
    replaced = folder.with_name(f"{folder.name}.replaced")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(replaced, ignore_errors=True)
    staging.mkdir(parents=True)
    write(staging)
    if folder.exists():
        folder.rename(replaced)
    staging.rename(folder)
    shutil.rmtree(replaced, ignore_errors=True)


def _store_pairs(folder, pairs_identity, rows, provenance):
    """Write the benchmark's pair table, removing every method stored for other pairs."""
    pairs = rows.drop_duplicates("case_id")[_pair_columns(rows)].reset_index(drop=True)

    def write(staging):
        pairs.to_csv(staging / PAIRS, index=False, compression=_COMPRESSION)
        _write_json(staging / PAIRS_RECORD, {"identity": pairs_identity, **provenance})

    _replace_folder(folder, write)


def store_method_results(folder, pairs_identity, name, identity, rows, *, pairs_provenance,
                         provenance, certificates=None):
    """Write one method's rows with their identity, replacing that method's earlier rows.

    The first method stored for a set of pairs writes the pair table; a store for other
    pairs replaces the benchmark folder, because the rows of every stored method refer to
    the old pairs. Every later method must have rows for exactly the stored pairs, with the
    same description of each.

    Args:
        folder: `results_folder` of the benchmark.
        pairs_identity: Identity of the benchmark's pairs; `stale_methods` compares it.
        name: Method name, as recorded in the rows' "method" column.
        identity: Identity of the method's rows besides the pairs; `stale_methods`
            compares it.
        rows: The method's per-pair rows, with the pair columns of `PAIR_COLUMNS`.
        pairs_provenance: Facts about the pairs recorded but not compared, such as the
            evaluation context.
        provenance: Facts about the method's rows recorded but not compared, such as the
            device and runtime.
        certificates: The method's rows on non-isomorphic pairs, or None.

    Raises:
        ValueError: The rows belong to another method, or their pairs differ from the
            stored pairs.
    """
    folder = Path(folder)
    if set(rows["method"]) != {name} or (
            certificates is not None and set(certificates["method"]) != {name}):
        raise ValueError(f"The rows to store under {name} hold other methods.")
    if not (folder / PAIRS_RECORD).is_file() or changed_parts(
            _read_json(folder / PAIRS_RECORD)["identity"], pairs_identity):
        _store_pairs(folder, pairs_identity, rows, pairs_provenance)
    pairs = pd.read_csv(folder / PAIRS)
    columns = _pair_columns(rows)
    if columns != list(pairs.columns):
        raise ValueError(f"The rows of {name} describe pairs by {columns}, the stored pairs by "
                         f"{list(pairs.columns)}.")
    described = rows.drop_duplicates("case_id")[columns]
    # Compare as the CSV reads back, so numbers and missing values compare equal.
    written = pd.read_csv(io.StringIO(described.to_csv(index=False)))
    merged = pairs.merge(written, on="case_id", how="outer", suffixes=("", " now"),
                         indicator=True)
    differs = merged["_merge"] != "both"
    for column in columns[1:]:
        differs |= ~(merged[column].eq(merged[f"{column} now"])
                     | (merged[column].isna() & merged[f"{column} now"].isna()))
    if differs.any():
        raise ValueError(f"The rows of {name} are for other pairs than those stored in {folder}, "
                         f"such as {merged.loc[differs, 'case_id'].iloc[0]}.")
    position = pd.Series(range(len(pairs)), index=pairs["case_id"])
    results = rows.drop(columns=columns).reset_index(drop=True)
    results.insert(0, "pair", rows["case_id"].map(position).to_numpy())

    def write(staging):
        results.to_csv(staging / RESULTS, index=False, compression=_COMPRESSION)
        if certificates is not None:
            certificates.to_csv(staging / CERTIFICATES, index=False, compression=_COMPRESSION)
        _write_json(staging / RECORD, {"identity": identity, "columns": list(rows.columns),
                                       **provenance})

    _replace_folder(folder / name, write)


def _read_method(folder, pairs, name):
    """Rows and certificates (or None) of one stored method, and its record."""
    method = Path(folder) / name
    record = _read_json(method / RECORD)
    results = pd.read_csv(method / RESULTS)
    described = pairs.iloc[results["pair"].to_numpy()].reset_index(drop=True)
    rows = pd.concat([results.drop(columns="pair"), described], axis=1)[record["columns"]]
    certificates = method / CERTIFICATES
    return rows, pd.read_csv(certificates) if certificates.is_file() else None, record


def _combine(folder, names):
    """Rows, certificates and records of the named stored methods, in the order named."""
    pairs = pd.read_csv(Path(folder) / PAIRS)
    rows, certificates, records = [], [], {}
    for name in names:
        method_rows, method_certificates, records[name] = _read_method(folder, pairs, name)
        rows.append(method_rows)
        if method_certificates is not None:
            certificates.append(method_certificates)
    certificates = pd.concat(certificates, ignore_index=True) if certificates else None
    return pd.concat(rows, ignore_index=True), certificates, records


def load_method_results(folder, pairs_identity, identities):
    """Rows of the named methods, whose stored identities must all match the current ones.

    Args:
        folder: `results_folder` of the benchmark.
        pairs_identity: Identity of the benchmark's pairs.
        identities: Current identity of each method's rows, keyed by method name, in the
            order the rows are returned.

    Returns:
        The pair rows, the certificate rows or None, the pairs record and each method's
        record, keyed by name.

    Raises:
        StaleBenchmarkResults: A method has no stored rows, or a part of its identity or
            of the pairs changed; the error names every such method.
    """
    stale = stale_methods(folder, pairs_identity, identities)
    if stale:
        raise StaleBenchmarkResults(folder, stale)
    rows, certificates, records = _combine(folder, list(identities))
    return rows, certificates, _read_json(Path(folder) / PAIRS_RECORD), records


def is_stored_results(folder):
    """Whether `folder` holds stored benchmark results rather than a workspace comparison."""
    return (Path(folder) / PAIRS_RECORD).is_file()


def read_results(folder, order=()):
    """Rows of every stored method without checking their identity, for showing a folder's
    results as they were stored.

    Args:
        folder: `results_folder` of the benchmark.
        order: Method names in the order to return their rows; other stored methods follow
            in alphabetical order.

    Returns:
        The pair rows, the certificate rows or None, and the pairs record.
    """
    folder = Path(folder)
    stored = sorted(path.name for path in folder.iterdir() if (path / RECORD).is_file())
    names = [name for name in order if name in stored]
    names += [name for name in stored if name not in names]
    rows, certificates, _ = _combine(folder, names)
    return rows, certificates, _read_json(folder / PAIRS_RECORD)

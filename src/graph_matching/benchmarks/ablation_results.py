"""Store ablation evaluations with the same pair index and method records as other benchmarks."""

import hashlib
import re

import pandas as pd

from .benchmark_results import PAIR_COLUMNS, read_results, results_folder, store_method_results


_BENCHMARKS = {
    "clean": "ablations",
    "flip": "ablations_flip",
    "swap": "ablations_swap",
}
_MODEL_CHECKPOINTS = {
    "flow": "learned_flow_with_recovery",
    "learned_flow": "learned_flow_with_recovery",
    "learned_flow_with_recovery": "learned_flow_with_recovery",
    "score_only": "recovery_network",
    "recovery_network": "recovery_network",
    "spectral_score": "spectral_score_network",
    "spectral_score_network": "spectral_score_network",
}
_ROW_ALIASES = {
    "exact": "correct",
    "mismatches": "mismatched_edges",
    "planted_mismatches": "planted_mismatched_edges",
    "node_accuracy": "vertex_accuracy",
    "removed": "removed_edges",
    "added": "added_edges",
}


def _folders(root, dataset_id, split):
    if split not in {"validation", "test"}:
        raise ValueError(f"Unknown ablation split {split!r}.")
    if re.fullmatch(r"[a-zA-Z0-9_-]+", dataset_id) is None:
        raise ValueError(f"Invalid dataset identifier {dataset_id!r}.")
    return {protocol: results_folder(root, dataset_id, f"{benchmark}_{split}")
            for protocol, benchmark in _BENCHMARKS.items()}


def _method_name(config):
    if re.fullmatch(r"[a-z0-9_]+(?:/[a-z0-9_]+)*", config) is None:
        raise ValueError(f"Invalid ablation configuration {config!r}.")
    return config.replace("/", "_")


def _normalize_rows(rows, seed):
    rows = pd.DataFrame(rows).copy()
    if rows.empty:
        raise ValueError("Provide ablation results to store.")
    rows = rows.rename(columns={old: new for old, new in _ROW_ALIASES.items() if new not in rows})
    unknown = set(rows["protocol"]) - _BENCHMARKS.keys()
    if unknown:
        raise ValueError(f"Unknown ablation protocols: {unknown}.")
    names = {config: _method_name(config) for config in rows["config"].unique()}
    if len(set(names.values())) != len(names):
        raise ValueError("Ablation configuration names collide as benchmark method folders.")
    rows["method"] = rows["config"].map(names)
    if "seed" not in rows:
        rows["seed"] = seed
    elif not rows["seed"].eq(seed).all():
        raise ValueError("Ablation rows must use the recorded model seed.")
    return rows


def _checkpoint(model, checkpoints):
    name = _MODEL_CHECKPOINTS.get(model)
    if name is None:
        return None
    record = checkpoints.get(name, checkpoints.get(model))
    if record is None and name == "learned_flow_with_recovery":
        record = checkpoints.get("learned_flow")
    if record is None or not record.get("sha256"):
        raise ValueError(f"The ablation for {model} needs a checkpoint SHA-256 in its provenance.")
    return {key: value for key, value in record.items() if key != "checkpoint"}


def _pair_identity(rows, protocol, evaluation):
    columns = [column for column in PAIR_COLUMNS if column in rows] + ["draw_hash"]
    pairs = rows[columns].drop_duplicates()
    if pairs["case_id"].duplicated().any():
        raise ValueError(f"Methods disagree on the description of {protocol} pairs.")
    if rows[["method", "case_id"]].duplicated().any():
        raise ValueError(f"A method has duplicate rows for {protocol} pairs.")
    if not rows.groupby("method")["case_id"].size().eq(len(pairs)).all():
        raise ValueError(f"Methods must cover the same {protocol} pairs.")
    identity = {key: evaluation[key] for key in ("split", "dataset_id", "cases_fingerprint")}
    if "dataset_sha256" in evaluation:
        identity["dataset_sha256"] = evaluation["dataset_sha256"]
    ordered = pairs.sort_values("case_id", ignore_index=True)
    identity["pairs_fingerprint"] = hashlib.sha256(
        ordered.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    return dict(identity, protocol=protocol)


def _protocol_rows(rows, protocol):
    if "draw_hash" not in rows or rows["draw_hash"].isna().any():
        raise ValueError(f"Each {protocol} pair needs its input fingerprint.")
    if protocol == "clean":
        return rows.drop(columns=[*PAIR_COLUMNS[5:], "draw_id"], errors="ignore")
    rows = rows.copy()
    if "draw_id" in rows and rows["draw_id"].notna().all():
        if "source_case_id" not in rows:
            rows["source_case_id"] = rows["case_id"]
        else:
            rows["source_case_id"] = rows["source_case_id"].fillna(rows["case_id"])
        rows["case_id"] = rows.pop("draw_id")
    if "case_set" not in rows:
        rows["case_set"] = "frozen pairs"
    return rows


def store_ablation_results(root, rows, *, evaluation, checkpoints, settings, code, seed=0):
    """Write clean, flip and swap results as independent native benchmarks.

    All methods within a protocol share an identical pair index. Supplying the hash
    of each pair's inputs binds that index to the evaluation graphs and starts.
    The caller can stage the root with its validation selection and paired summaries
    before publishing the complete study directory.

    Args:
        root: The study's benchmark_results directory.
        rows: Local validation or test result rows with one row per pair and
            configuration. Standard benchmark metrics and ablation diagnostics are
            preserved. Each row carries a unique pair case_id (or draw_id when
            noisy) within its configuration and a draw_hash of the inputs. It
            identifies its config, model, initializer, step count, and decoder.
        evaluation: Evaluation context with split, dataset ID, and case fingerprint.
        checkpoints: The frozen model's round records keyed by its registered name.
        settings: The ablation run settings.
        code: Fingerprint of the ablation and the code it depends on.
        seed: Model initialization seed recorded in the method identity.

    Returns:
        The folders written, keyed by protocol.
    """
    folders = _folders(root, evaluation["dataset_id"], evaluation["split"])
    rows = _normalize_rows(rows, seed)
    prepared = []
    for protocol, protocol_rows in rows.groupby("protocol", sort=False):
        protocol_rows = _protocol_rows(protocol_rows, protocol)
        pair_identity = _pair_identity(protocol_rows, protocol, evaluation)
        hashes = protocol_rows.drop_duplicates("case_id").set_index("case_id")["draw_hash"]
        pair_evaluation = dict(evaluation, protocol=protocol)
        if protocol != "clean":
            noise = {"levels": protocol_rows["level"].drop_duplicates().tolist(),
                     "draws": settings[f"{protocol}_draws"], "seed": settings[f"{protocol}_seed"]}
            pair_evaluation["ablation_noise"] = noise
            pair_identity["ablation_noise"] = noise
        pair_provenance = dict(evaluation=pair_evaluation, draw_hashes=hashes.sort_index().to_dict())
        methods = []
        for method, method_rows in protocol_rows.groupby("method", sort=False):
            fields = ["model", "initializer", "steps", "decoder"]
            spec = method_rows[fields].drop_duplicates()
            if len(spec) != 1:
                raise ValueError(f"Rows of {method} have different ablation configurations.")
            config = spec.iloc[0].to_dict()
            checkpoint = _checkpoint(config["model"], checkpoints)
            method_settings = dict(config, batch_size=settings["batch_size"])
            if config["decoder"] == "wl_anchor":
                method_settings["max_anchor_guesses"] = settings["max_anchor_guesses"]
            identity = dict(settings=method_settings, code=code, seed=seed)
            if checkpoint is not None:
                identity["model"] = checkpoint["sha256"]
            provenance = {"backend": evaluation.get("backend", {})}
            if checkpoint is not None:
                provenance["trained round"] = checkpoint
            methods.append((method, identity, method_rows.drop(columns="draw_hash", errors="ignore"),
                            provenance))
        prepared.append((protocol, pair_identity, pair_provenance, methods))
    for protocol, pair_identity, pair_provenance, methods in prepared:
        for method, identity, method_rows, provenance in methods:
            store_method_results(folders[protocol], pair_identity, method, identity, method_rows,
                                 pairs_provenance=pair_provenance,
                                 provenance=provenance)
    return {protocol: folders[protocol] for protocol, *_ in prepared}


def read_ablation_results(root, dataset_id, split):
    """Return stored ablation rows for each recorded protocol."""
    return {protocol: read_results(folder)[0]
            for protocol, folder in _folders(root, dataset_id, split).items()
            if folder.is_dir()}

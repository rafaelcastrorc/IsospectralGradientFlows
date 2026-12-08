"""Evaluate frozen flow budgets, initializers, and decoders on paired graph inputs."""

from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd

from . import ablation_cases, ablation_inference, ablation_results, evaluation, noise_benchmark
from ..data import permutations
from ..models import flows, spectral_scores
from ..solvers import anchor_search, spectral

INITIALIZERS = ("haar", "spectral")
MODEL_NAMES = {
    "flow": ablation_inference.FLOW_MODEL,
    "score_only": ablation_inference.RECOVERY_MODEL,
    "spectral_score": ablation_inference.SPECTRAL_MODEL,
}
METRICS = ("correct", "observed_exact", "valid", "vertex_accuracy", "planted_node_accuracy",
           "chance", "mismatched_edges", "planted_mismatched_edges", "as_good_as_planted",
           "edge_correctness", "seconds", "init_seconds", "model_seconds", "decoder_seconds")


@dataclass(frozen=True)
class Config:
    initializer: str
    steps: int
    decoder: str
    model: str = "flow"

    @property
    def key(self):
        return f"{self.model}/{self.initializer}/{self.steps}/{self.decoder}"


REFERENCES = (
    Config("haar", 0, "hungarian", "score_only"),
    Config("spectral", 0, "hungarian", "spectral_seed"),
    Config("spectral", 0, "hungarian", "spectral_score"),
)
PRIMARY = tuple(Config("haar", steps, "hungarian") for steps in (0, 30))


@dataclass(frozen=True)
class Settings:
    """Fixed budgets and independent draw protocols for a frozen ablation."""

    max_anchor_guesses: int = 4
    flip_draws: int = 3
    swap_draws: int = 3
    flip_seed: int = ablation_cases.FLIP_SEED
    swap_seed: int = ablation_cases.SWAP_SEED
    batch_size: int = 16

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if self.batch_size == 0:
            raise ValueError("batch_size must be positive")


def _grid(budgets=ablation_inference.FLOW_BUDGETS):
    return tuple(Config(init, steps, decoder)
                 for init, steps, decoder in product(INITIALIZERS, budgets, ablation_inference.DECODERS))


def _test_configs(selected):
    matched = tuple(Config(selected.initializer, steps, selected.decoder) for steps in (0, 30))
    return tuple(dict.fromkeys((*PRIMARY, selected, *matched, *REFERENCES)))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _code():
    modules = (ablation_cases, ablation_inference, ablation_results, evaluation, noise_benchmark,
               permutations, flows, spectral_scores, anchor_search, spectral)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), *(Path(module.__file__) for module in modules))}


def _validation_identity(context, models, settings, code):
    if context["split"] != "validation":
        raise ValueError("Expected frozen validation cases")
    return dict(dataset_id=context["dataset_id"], dataset_sha256=context["dataset_sha256"],
                cases_fingerprint=context["cases_fingerprint"], settings=asdict(settings), code=code,
                checkpoints={name: {k: v for k, v in spec.items() if k != "checkpoint"}
                             for name, spec in models.metadata.items()})


def _draw_fingerprint(case):
    """Bind a draw to its graph inputs, label, start, and clean target."""
    digest = hashlib.sha256()
    for key in ("A", "B", "T0", "P", "A_raw", "B_raw", "B_clean_raw"):
        value = np.ascontiguousarray(case[key] if key != "B_clean_raw" else
                                     case.get(key, case["B_raw"]))
        digest.update(f"{key}:{value.shape}:{value.dtype}".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _by_score(configs):
    groups = {}
    for config in configs:
        groups.setdefault((config.initializer, config.model, config.steps), []).append(config)
    return groups


def _pair_info(case, protocol, level, draw):
    removed, added = case.get("removed_edges", 0), case.get("added_edges", 0)
    return dict(protocol=protocol, level=level, draw=draw, case_set="frozen pairs",
                source_case_id=case.get("source_case_id", case["case_id"]),
                draw_id=case["case_id"], draw_hash=_draw_fingerprint(case),
                removed_edges=removed, added_edges=added, changed_edges=removed + added)


def _evaluate_group(cases, configs, *, protocol, level, draw, models, settings, seed):
    rows = []
    score_groups = _by_score(configs)
    initializers = tuple(dict.fromkeys(config.initializer for config in configs))
    parameters = {name: sum(p.numel() for p in models.models[native].parameters())
                  for name, native in MODEL_NAMES.items()}
    refine = any(config.decoder != "hungarian" for config in configs)
    for batch in evaluation._batches(cases, settings.batch_size):
        inputs = {key: np.stack([case[key] for case in batch]) for key in ("A", "B", "T0")}
        states = {}
        for init in initializers:
            started = perf_counter()
            states[init] = models.initialize(inputs, init), (perf_counter() - started) / len(batch)
        matrices = {}
        for init, model, steps in score_groups:
            started = perf_counter()
            scores = models.score(inputs, states[init][0], model=model, steps=steps)
            if scores.shape != inputs["A"].shape:
                raise ValueError(f"Expected one score matrix per pair, got {scores.shape}")
            matrices[init, model, steps] = scores, (perf_counter() - started) / len(batch)
        for i, case in enumerate(batch):
            A, B = case["A_raw"], case["B_raw"]
            classes, refinement = None, 0.0
            if refine:
                started = perf_counter()
                classes = anchor_search.joint_color_classes(A, B)
                refinement = perf_counter() - started
            info = _pair_info(case, protocol, level, draw)
            for (init, model, steps), variants in score_groups.items():
                scores, model_seconds = matrices[init, model, steps]
                decoded = ablation_inference.decode_scores(
                    A, B, scores[i], decoders=tuple(config.decoder for config in variants),
                    max_anchor_guesses=settings.max_anchor_guesses,
                    classes=classes, refinement_seconds=refinement)
                for config in variants:
                    result = decoded[config.decoder]
                    predicted = result.permutation
                    row = evaluation.result_row(case, config.key, seed, predicted, parameters.get(model, 0))
                    valid = permutations.is_permutation_matrix(predicted, case["n"])
                    planted = (float(np.mean(predicted.argmax(axis=1) == case["P"].argmax(axis=1)))
                               if valid else 0.0)
                    init_seconds = states[init][1]
                    rows.append(dict(row, **info, config=config.key, initializer=init, model=model,
                                     steps=steps, decoder=config.decoder, valid=valid,
                                     observed_exact=valid and row["mismatched_edges"] == 0,
                                     planted_node_accuracy=planted, chance=1 / case["n"],
                                     decoder_status=result.status, anchor_guesses=result.anchor_guesses,
                                     init_seconds=init_seconds, model_seconds=model_seconds,
                                     decoder_seconds=result.seconds,
                                     seconds=init_seconds + model_seconds + result.seconds,
                                     timing="batch_amortized", batch_size=len(batch)))
    return pd.DataFrame(rows)


def _groups(cases, settings):
    return ablation_cases.case_groups(
        cases, flip_draws=settings.flip_draws, swap_draws=settings.swap_draws,
        flip_seed=settings.flip_seed, swap_seed=settings.swap_seed)


def _evaluate(cases, models, settings, seed, configs_by_protocol, *, clean=None, progress=None):
    frames, coverage = [], []
    for protocol, level, draw, group in _groups(cases, settings):
        if progress is not None:
            progress(f"{protocol} {level}, draw {draw + 1}: {len(group)} pairs")
        eligible = {case.get("source_case_id", case["case_id"]) for case in group}
        coverage.append(dict(protocol=protocol, level=level, draw=draw, eligible=len(group),
                             skipped=len(cases) - len(group),
                             skipped_case_ids=json.dumps(sorted(case["case_id"] for case in cases
                                                               if case["case_id"] not in eligible))))
        if group:
            frame = clean if protocol == "clean" and clean is not None else _evaluate_group(
                group, configs_by_protocol[protocol], protocol=protocol, level=level, draw=draw,
                models=models, settings=settings, seed=seed)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(coverage)


def _check_baseline(rows, baseline):
    """Check locally computed native baseline rows before validation selection."""
    for config, name in ((PRIMARY[1], "learned_flow_with_recovery"),
                         (REFERENCES[0], "recovery_network"),
                         (REFERENCES[2], "spectral_score_network")):
        columns = ["correct", "mismatched_edges"]
        actual = rows.loc[rows.config.eq(config.key)].set_index("case_id")[columns].sort_index()
        expected = baseline.loc[baseline.method.eq(name)].set_index("case_id")[columns].sort_index()
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def _select(rows):
    candidates = rows.loc[rows.model.eq("flow")]
    rates = (candidates.groupby(["config", "family", "n"], sort=True).correct.mean()
             .groupby("config", sort=True).mean())
    config = candidates.loc[candidates.config.eq(rates.idxmax())].iloc[0]
    return Config(config.initializer, int(config.steps), config.decoder)


def _contrasts(configs):
    keys = {config.key for config in configs}
    for config in configs:
        if config.model == "flow":
            for factor, baseline in (
                ("steps", Config(config.initializer, 0, config.decoder)),
                ("initializer", Config("haar", config.steps, config.decoder)),
                ("decoder", Config(config.initializer, config.steps, "hungarian")),
                ("anchor", Config(config.initializer, config.steps, "wl_hungarian")),
            ):
                if (factor != "anchor" or config.decoder == "wl_anchor") and (
                        baseline.key in keys and baseline != config):
                    yield factor, baseline.key, config.key
    yield "recovery_training", REFERENCES[0].key, PRIMARY[0].key
    yield "spectral_recovery", REFERENCES[1].key, REFERENCES[2].key


def _scopes(frame, metrics):
    overall = frame[metrics].mean().to_frame().T.assign(scope="micro", rows=len(frame))
    tables = [overall]
    for levels, scope in ((["family"], "family"), (["n"], "size"),
                          (["family", "n"], "family_size")):
        groups = frame.groupby(levels, sort=True)
        rates = groups[metrics].mean()
        tables.extend((rates.assign(scope=scope, rows=groups.size()).reset_index(),
                       rates.mean().to_frame().T.assign(scope=f"macro_{scope}", rows=len(frame))))
    return pd.concat(tables, ignore_index=True)


def _summaries(rows):
    group_columns = ["protocol", "level", "config"]
    return pd.concat([_scopes(frame, list(METRICS)).assign(**dict(zip(group_columns, keys)))
                      for keys, frame in rows.groupby(group_columns, sort=True)], ignore_index=True)


def _paired(rows, configs_by_protocol):
    tables = []
    metrics = ["correct", "observed_exact", "planted_node_accuracy", "as_good_as_planted"]
    for (protocol, level), frame in rows.groupby(["protocol", "level"], sort=True):
        by_config = {key: group.set_index("draw_id").sort_index()
                     for key, group in frame.groupby("config")}
        for factor, before, after in _contrasts(configs_by_protocol[protocol]):
            a, b = by_config[before], by_config[after]
            if not a.draw_hash.equals(b.draw_hash):
                raise ValueError(f"Draw identity differs for {before} and {after}")
            differences = b[metrics].astype(float) - a[metrics].astype(float)
            differences["fixes"] = (~a.correct & b.correct).astype(int)
            differences["breaks"] = (a.correct & ~b.correct).astype(int)
            differences[["family", "n"]] = a[["family", "n"]]
            deltas = _scopes(differences, [*metrics, "fixes", "breaks"])
            counts = ~deltas.scope.str.startswith("macro")
            deltas.loc[counts, ["fixes", "breaks"]] = deltas.loc[counts, ["fixes", "breaks"]].mul(
                deltas.loc[counts, "rows"], axis=0).round()
            deltas.loc[~counts, ["fixes", "breaks"]] = np.nan
            tables.append(deltas.rename(columns={metric: f"delta_{metric}" for metric in metrics})
                          .assign(protocol=protocol, level=level, factor=factor, baseline=before,
                                  candidate=after))
    return pd.concat(tables, ignore_index=True)


def _save(folder, rows, coverage, configs, *, context, models, settings, code, seed, plan):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".ablations-") as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        ablation_results.store_ablation_results(
            staging / "benchmark_results", rows, evaluation=context, checkpoints=models.metadata,
            settings=asdict(settings), code=code, seed=seed)
        _summaries(rows).to_csv(staging / "summary.csv", index=False)
        _paired(rows, configs).to_csv(staging / "paired.csv", index=False)
        coverage.to_csv(staging / "coverage.csv", index=False)
        (staging / "study.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        staging.rename(folder)
    return folder


def run_validation(cases, context, models, settings, *, root, baseline, seed=0, progress=print):
    """Run the full clean grid, then run the locked comparisons on paired noise."""
    code = _code()
    identity = _validation_identity(context, models, settings, code)
    identity["seed"] = seed
    clean_grid = (*_grid(), *REFERENCES)
    clean = _evaluate_group(cases, clean_grid, protocol="clean", level="clean", draw=0,
                            models=models, settings=settings, seed=seed)
    _check_baseline(clean, baseline)
    selected = _select(clean)
    noise = tuple(dict.fromkeys((*_grid((0, 30)), selected, *REFERENCES)))
    configs = dict(clean=clean_grid, flip=noise, swap=noise)
    plan = dict(identity=identity, selected=asdict(selected),
                selection_rule="highest clean family/size macro exact rate; ties by configuration key",
                test_configs=[asdict(config) for config in _test_configs(selected)])
    folder = Path(root) / context["dataset_id"][:24] / "validation" / _digest(plan)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder) + ".lock"):
        if folder.is_dir():
            return folder
        rows, coverage = _evaluate(cases, models, settings, seed, configs, clean=clean,
                                   progress=progress)
        return _save(folder, rows, coverage, configs, context=context, models=models,
                     settings=settings, code=code, seed=seed, plan=plan)


def run_test(validation_folder, context, models, settings, *, load_test, confirm, seed=0,
             progress=print):
    """Reuse the saved validation selection and read the test split after confirmation."""
    validation_folder = Path(validation_folder)
    plan = json.loads((validation_folder / "study.json").read_text(encoding="utf-8"))
    code = _code()
    identity = _validation_identity(context, models, settings, code)
    identity["seed"] = seed
    configs = _test_configs(Config(**plan["selected"]))
    if (plan["identity"] != identity or _digest(plan) != validation_folder.name
            or plan["test_configs"] != [asdict(config) for config in configs]):
        raise ValueError("The saved validation plan or its inputs changed. Run validation again.")
    folder = validation_folder.parent.parent / "test" / validation_folder.name
    if not confirm("show the completed ablation test" if folder.is_dir() else
                   "evaluate the locked ablation on held-out test pairs"):
        return None
    folder.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder) + ".lock"):
        if folder.is_dir():
            return folder
        cases, _, test_context = load_test()
        if test_context["split"] != "test" or test_context["dataset_id"] != context["dataset_id"]:
            raise ValueError("Expected the held-out split of the validation dataset")
        by_protocol = dict(clean=configs, flip=configs, swap=configs)
        rows, coverage = _evaluate(cases, models, settings, seed, by_protocol, progress=progress)
        return _save(folder, rows, coverage, by_protocol, context=test_context, models=models,
                     settings=settings, code=code, seed=seed, plan=plan)

"""Load the exact completed spectral baselines and their frozen training inputs.

``load_baseline`` returns a :class:`BaselineBundle`; it does not train, evaluate,
or execute notebook setup cells.  The source files in the input archive are
static AST extracts of the original completed notebooks.  Both the archive and
each member are pinned here, including the checkpoint bytes read by PyTorch.

``load_reference_data`` returns only training pools and the original frozen
validation cases.  The trusted reference pickle contains additional splits,
but those are discarded and are never returned or evaluated by this API.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from types import ModuleType
from typing import Any, Callable
import zipfile


ARCHIVE_NAME = "Model_A_Warmstart_Inputs.zip"
ARCHIVE_SHA256 = "902f0fb2744650d1fb560868134ef58201a0e70e166fcbbba2013d6b455ea482"
DATASET_ID = "9624d142d7f6d6f3f1ba5aff4eca50dd7c8da8c77eac182426960c5f3da30d3a"
DATASET_SHA256 = "2eab78aad9cf3266aa61d4237d2cad5cfce59619f22c0ca23b2f21dbcc62dd4f"
DATASET_MEMBER = f"gi_experiments/datasets/{DATASET_ID[:24]}/data.pkl"
ASSET_SHA256 = {
    "manifest.json": "49c9d9dee5f9ce2fdc60cf06cf61949c8eb5526f2cc8ad6ce5ac072ee5c41c13",
    "sr/best.pt": "236e3c223a5e35208e8a4473469e20f40de0c14fd93bd3d31eb265cd86a4c9c8",
    "sr/completed.ipynb": "abf422d8b029bb31e12b71e668d7c18600205029ba6807c288a6ccebf22d5cef",
    "sr/definitions.py": "8aead3f5a1c79c61b5057fdb0fedfdbcc37df0ca4096d093ab276d23cdb98245",
    "sr/result.json": "15a504cafc46ac39a38693f6fb9903a0c960673ed7b4c23ed4d0e98b4de1d11f",
    "sr/settings.json": "d5aaadbac3805cb9602e7e8a8fed89aa2d0c028e26fd23ac7435167e7e91215a",
    "sre/best.pt": "57450553f583b0520e0291be4cba87a57d3089a8ec45e2f7b6625393cd006770",
    "sre/completed.ipynb": "56c1bd53beadf4d3870f11ee506fc4ab14aeb9304de47b07ce084026c2f22e9f",
    "sre/definitions.py": "bb48e18a358d3682dfaa200f987087008862cddd0182facdc1353d5b6ffde993",
    "sre/result.json": "330a027e52cc1fbdd71f766ddabf1af7d574e909ae1d9dd3bc0b79c93c9bc4b3",
    "sre/settings.json": "8bf0965f19d1e4acfd4030b593c88896b60226953e9c1f6872c3dcd39adcc02a",
}
EXPERIMENT_IDS = {
    "sr": "707459eb113df3c6a17b8b5c29672a188bd63196cddf8f0fc7cea6a0a63304ec",
    "sre": "fbfd886f17425bdde2075892f28f92d4219141162bd693c5d24ab6dc713ffeb0",
}
BEST_UPDATES = {"sr": 7000, "sre": 29000}


@dataclass(frozen=True)
class BaselineBundle:
    """A trainable model loaded at its recorded validation-best checkpoint.

    ``loss`` and ``loss_name`` are ``sr`` or ``sre``.  The full historical loss
    name is retained in ``provenance["historical_loss_name"]``.
    ``module`` exposes the unmodified source sampler, loss factories, trainer,
    and evaluator.  ``provenance`` includes the original settings and results.
    The caller controls training mode, numerical policy, and optimizer state.
    """

    loss: str
    loss_name: str
    module: ModuleType
    model: Any
    loss_fn: Callable[..., Any]
    provenance: dict[str, Any]
    asset_root: Path


@dataclass(frozen=True)
class ReferenceData:
    """Training and frozen validation inputs, with no test-split interface."""

    train_pools: dict[int, list[dict[str, Any]]]
    validation_cases: list[dict[str, Any]]
    dataset_id: str
    provenance: dict[str, Any]
    dataset_path: Path


def _verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")
    return data


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _extract_definitions(notebook_bytes: bytes) -> bytes:
    """Reproduce the archived qa_loader's extraction without executing cells."""
    notebook = json.loads(notebook_bytes)
    pieces: list[str] = []
    allowed = (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
               ast.Assign, ast.AnnAssign)
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if "LIBRARY_VERSION =" in source or "for loss_name in loss_names:" in source:
            continue
        nodes = ast.parse(source).body
        if "compute = runtime.configure_torch" in source:
            pieces.extend(ast.get_source_segment(source, node) for node in nodes
                          if isinstance(node, (ast.Import, ast.ImportFrom)))
        elif "def " in source or "class " in source:
            if "runtime.prepare()" in source or "dataset_path, dataset_id," in source:
                for node in nodes:
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                        pieces.append(ast.get_source_segment(source, node))
                    elif isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "training_settings"
                        for target in node.targets
                    ):
                        pieces.append(ast.get_source_segment(source, node))
            else:
                lines = source.splitlines()
                for node in nodes:
                    if isinstance(node, allowed):
                        first = min([node.lineno] + [decorator.lineno for decorator
                                    in getattr(node, "decorator_list", [])])
                        pieces.append("\n".join(lines[first - 1:node.end_lineno]))
    return "\n\n".join(pieces).encode("utf-8")


def _materialize_assets(repo_root: Path, cache_root: Path) -> Path:
    archive_bytes = _verified_bytes(repo_root / ARCHIVE_NAME, ARCHIVE_SHA256)
    destination = cache_root / "baseline_assets" / ARCHIVE_SHA256[:16]
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(ASSET_SHA256):
            raise ValueError("The baseline archive has unexpected or duplicate members.")
        for name, expected in ASSET_SHA256.items():
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch in baseline archive member {name}")
            target = destination / name
            if target.exists():
                _verified_bytes(target, expected)
            else:
                _atomic_write(target, data)
    return destination


def load_baseline(
    loss: str,
    repo_root: str | Path,
    cache_root: str | Path,
    device: Any = "cpu",
) -> BaselineBundle:
    """Load the exact completed SR or SRE model without running its notebook.

    The checkpoint is a validation-selected trained baseline, not a training
    resume file.  New optimizers and new experiment outputs belong to the caller.
    Neither this function nor importing its definitions changes Torch's global
    deterministic/TF32 policy.
    """
    if loss not in EXPERIMENT_IDS:
        raise ValueError("loss must be 'sr' or 'sre'")
    repo_root, cache_root = Path(repo_root).resolve(), Path(cache_root).resolve()
    root = _materialize_assets(repo_root, cache_root)
    selected = root / loss
    notebook = _verified_bytes(selected / "completed.ipynb", ASSET_SHA256[f"{loss}/completed.ipynb"])
    definitions = _verified_bytes(selected / "definitions.py", ASSET_SHA256[f"{loss}/definitions.py"])
    if _extract_definitions(notebook) != definitions:
        raise ValueError("Static source definitions differ from the completed notebook.")
    # Hash the same in-memory bytes subsequently passed to the deserializer.
    checkpoint_bytes = _verified_bytes(selected / "best.pt", ASSET_SHA256[f"{loss}/best.pt"])
    result = json.loads(_verified_bytes(selected / "result.json", ASSET_SHA256[f"{loss}/result.json"]))
    settings = json.loads(_verified_bytes(selected / "settings.json", ASSET_SHA256[f"{loss}/settings.json"]))

    import torch

    module_name = f"_isospectral_completed_{loss}_{ASSET_SHA256[f'{loss}/definitions.py'][:16]}"
    module = ModuleType(module_name)
    module.__file__ = str(selected / "definitions.py")
    module.__dict__.update(WORK_ROOT=cache_root / "source_runtime" / loss,
                           QUICK_CHECK=False, REFERENCE_SEED=0, sys=sys)
    sys.modules[module_name] = module
    try:
        exec(compile(definitions, module.__file__, "exec"), module.__dict__)
        module.DEVICE = torch.device(device)
        module._ASSET_LOSS_KEY = loss
        model, loss_fn = module.spectral_model_and_loss(result)
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        if (checkpoint.get("experiment_id") != EXPERIMENT_IDS[loss]
                or checkpoint.get("step") != BEST_UPDATES[loss]
                or result.get("experiment_id") != EXPERIMENT_IDS[loss]
                or result.get("best_update") != BEST_UPDATES[loss]):
            raise ValueError("The checkpoint's experiment identity or update is inconsistent.")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(device).eval()
    except BaseException:
        if sys.modules.get(module_name) is module:
            del sys.modules[module_name]
        raise
    provenance = {
        "historical_loss_name": result["loss_name"],
        "archive_sha256": ARCHIVE_SHA256,
        "checkpoint_sha256": ASSET_SHA256[f"{loss}/best.pt"],
        "notebook_sha256": ASSET_SHA256[f"{loss}/completed.ipynb"],
        "definitions_sha256": ASSET_SHA256[f"{loss}/definitions.py"],
        "experiment_id": checkpoint["experiment_id"],
        "checkpoint_update": checkpoint["step"],
        "checkpoint_selection_score": checkpoint["score"],
        "checkpoint_path": str(selected / "best.pt"),
        "settings": settings,
        "result": result,
    }
    return BaselineBundle(loss=loss, loss_name=loss, module=module,
                          model=model, loss_fn=loss_fn, provenance=provenance,
                          asset_root=selected)


def _resolve_dataset(repo_root: Path, cache_root: Path, override: str | Path | None) -> Path:
    if override is not None:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Reference data.pkl was not found: {path}")
        return path
    relative = Path("gi_experiments") / "datasets" / DATASET_ID[:24] / "data.pkl"
    cached = cache_root / "reference_data" / DATASET_ID[:24] / "data.pkl"
    for candidate in (cached, repo_root / relative, Path("/workspace") / relative):
        if candidate.is_file():
            return candidate
    archive_path = repo_root / "gi_experiments.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(
            "The frozen reference dataset is unavailable. Provide dataset_path or "
            f"place gi_experiments.zip in {repo_root}."
        )
    # Select the original dataset by its full archive path.  Other data.pkl files
    # in the same archive are distinct experiments and must not be substituted.
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist().count(DATASET_MEMBER) != 1:
            raise ValueError(f"Expected exactly one {DATASET_MEMBER} in {archive_path}")
        data = archive.read(DATASET_MEMBER)
    if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("The archived reference data.pkl has an unexpected SHA256.")
    _atomic_write(cached, data)
    return cached


def load_reference_data(
    repo_root: str | Path,
    cache_root: str | Path,
    module: ModuleType,
    dataset_path: str | Path | None = None,
) -> ReferenceData:
    """Return original training pools and frozen validation cases only.

    Verify the complete data.pkl byte hash before loading this trusted pickle.
    Preserve all stored validation permutations and starts; do not regenerate
    them.  SRE receives the original graph-only automorphism/parity metadata on
    train/validation only.  No test cases or test pools escape this function.
    """
    repo_root, cache_root = Path(repo_root).resolve(), Path(cache_root).resolve()
    path = _resolve_dataset(repo_root, cache_root, dataset_path)
    contents = _verified_bytes(path, DATASET_SHA256)
    stored = pickle.loads(contents)
    del contents
    if not isinstance(stored, dict) or stored.get("dataset_id") != DATASET_ID:
        raise ValueError("The frozen reference dataset identity is inconsistent.")
    train_pools = {int(n): [dict(record) for record in records]
                   for n, records in stored["pools"]["train"].items()}
    validation_cases = [dict(case) for case in stored["validation_cases"]]
    del stored
    symmetry_metadata = getattr(module, "_ASSET_LOSS_KEY", None) == "sre"
    if symmetry_metadata:
        train_pools, validation_cases = module.prepare_sign_orbit_metadata(
            train_pools, validation_cases,
            cache_root / "reference_data" / DATASET_ID[:24] / "symmetry_labels.json",
        )
    provenance = {
        "dataset_sha256": DATASET_SHA256,
        "dataset_id": DATASET_ID,
        "training_graphs": sum(len(records) for records in train_pools.values()),
        "training_sizes": sorted(train_pools),
        "validation_pairs": len(validation_cases),
        "validation_seed": 3401,
        "validation_cases_regenerated": False,
        "sign_metadata_prepared": symmetry_metadata,
        "exposed_splits": ["train", "validation"],
    }
    return ReferenceData(train_pools=train_pools, validation_cases=validation_cases,
                         dataset_id=DATASET_ID, provenance=provenance, dataset_path=path)

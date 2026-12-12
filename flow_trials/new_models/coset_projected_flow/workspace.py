"""Locate the P1_Isospectral_Gradient_Flows checkout, its frozen datasets and its trained
weights for `train.py` and `evaluate.py`.

Nothing here writes into the checkout: datasets are extracted from its archives into a
work folder beside this file.
"""
import os
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
# On the p1-isospectral filesystem this folder is new_models/coset_projected_flow and the
# checkout is two levels up.
DEFAULT_REPO = HERE.parent.parent / "P1_Isospectral_Gradient_Flows"
DEFAULT_WORK = HERE / "work"
# Dataset names of the command line, with the identifier and archive of each
# (`graph_matching.data.datasets.FrozenDataset`).
DATASETS = {
    "reference": ("9624d142d7f6d6f3f1ba5aff", "gi_experiments"),
    "hard_families": ("9acf8ebd677608dde3fd9517", "gi_experiments_hard_families"),
}
TWO_START_FLOW = "spectral_two_start_learned_flow"


def use_repo(repo):
    """Make the checkout's `graph_matching` importable and return the checkout's path.

    Args:
        repo: Path of the checkout, or None for the P1_REPO environment variable and then
            the checkout beside `new_models` on the filesystem.
    """
    repo = Path(repo or os.environ.get("P1_REPO") or DEFAULT_REPO).expanduser().resolve()
    source = repo / "src"
    if not (source / "graph_matching").is_dir():
        raise FileNotFoundError(f"No graph_matching package under {source}. Pass --repo.")
    sys.path.insert(0, str(source))
    _alias_numpy_core()
    return repo


def _alias_numpy_core():
    """Let NumPy 1 read the datasets, which NumPy 2 pickled under the name numpy._core."""
    import numpy
    if int(numpy.__version__.split(".")[0]) >= 2:
        return
    import numpy.core as core
    sys.modules.setdefault("numpy._core", core)
    for name in ("numeric", "multiarray", "umath", "_multiarray_umath"):
        sys.modules.setdefault(f"numpy._core.{name}", getattr(core, name))


def load_dataset(repo, name, work=DEFAULT_WORK):
    """Read one frozen dataset, extracting it from the checkout's archive the first time.

    Args:
        repo: Path of the checkout.
        name: "reference" or "hard_families".
        work: Folder that receives the extracted dataset.

    Returns:
        The dataset of `read_saved_dataset`: dataset_id, pools, validation_cases, test_cases.
    """
    from graph_matching.data.datasets import read_saved_dataset

    dataset_id, archive = DATASETS[name]
    member = f"gi_experiments/datasets/{dataset_id}/data.pkl"
    path = Path(work) / archive / member
    if not path.is_file():
        with zipfile.ZipFile(Path(repo) / f"{archive}.zip") as source:
            source.extract(member, Path(work) / archive)
    return read_saved_dataset(path, dataset_id)


def load_two_start_flow(repo, dataset_id, *, seed, device):
    """The latest trained round of the spectral two-start learned flow for one dataset.

    Args:
        repo: Path of the checkout.
        dataset_id: Identifier of the dataset the round was trained on.
        seed: Initialization seed of the model the weights load into.
        device: Device that runs the loaded model.

    Returns:
        The frozen model and its round metadata.
    """
    from graph_matching.benchmarks.methods import REFERENCE_MODELS
    from graph_matching.training.weight_rounds import load_latest_rounds

    models, checkpoints, missing = load_latest_rounds(
        {TWO_START_FLOW: REFERENCE_MODELS[TWO_START_FLOW]}, Path(repo) / "trained_weights",
        dataset_id, seed=seed, device=device)
    if missing:
        raise FileNotFoundError(f"No trained round of {TWO_START_FLOW} for dataset {dataset_id[:24]}.")
    return models[TWO_START_FLOW], checkpoints[TWO_START_FLOW]

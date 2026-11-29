"""Hosted notebook adapters and environment detection."""
import os
from pathlib import Path

from experiment_runtime import ComputeProvider, LocalProvider, RunpodProvider, StorageProvider

from .storage import ColabStorage, KaggleStorage


class ColabProvider(ComputeProvider):
    name = "colab"

    def __init__(self, *, mount_path: str | Path = "/content/drive",
                 upload_root: str | Path = "/content", storage: StorageProvider | None = None):
        super().__init__(storage if storage is not None else ColabStorage(mount_path, upload_root))


class KaggleProvider(ComputeProvider):
    name = "kaggle"

    def __init__(self, *, input_root: str | Path = "/kaggle/input",
                 output_root: str | Path = "/kaggle/working", storage: StorageProvider | None = None):
        super().__init__(storage if storage is not None else KaggleStorage(input_root, output_root))


def detect_provider() -> str:
    """Use host evidence, not the mere presence of an importable Colab package."""
    if any(os.environ.get(key) for key in ("RUNPOD_POD_ID", "RUNPOD_VOLUME_ID", "RUNPOD_GPU_COUNT")):
        return "runpod"
    if (os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
            or (Path("/kaggle/input").is_dir() and Path("/kaggle/working").is_dir())):
        return "kaggle"
    if (any(os.environ.get(key) for key in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION"))
            or Path("/var/colab/hostname").is_file()):
        return "colab"
    return "local"


def resolve_provider(name: str | ComputeProvider = "auto", **options) -> ComputeProvider:
    """Resolve the host or honor an explicit provider/instance, without preparing it."""
    if isinstance(name, ComputeProvider):
        if options:
            raise ValueError("Configure an explicit provider instance in its constructor.")
        return name
    choices = {"colab": ColabProvider, "kaggle": KaggleProvider,
               "runpod": RunpodProvider, "local": LocalProvider}
    if not isinstance(name, str):
        raise TypeError("Provider must be a name or a ComputeProvider instance.")
    selected = detect_provider() if name.casefold() == "auto" else name.casefold()
    if selected not in choices:
        raise ValueError("Provider must be auto, colab, kaggle, runpod, or local.")
    return choices[selected](**options)

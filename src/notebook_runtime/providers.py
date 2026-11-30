"""Hosted notebook adapters and environment detection."""
from collections.abc import Callable
import os
from pathlib import Path

from experiment_runtime.providers import ComputeProvider, LocalProvider, RunpodProvider
from experiment_runtime.storage import StorageProvider

from .storage import ColabStorage, KaggleStorage

_RUNPOD_ENV = ("RUNPOD_POD_ID", "RUNPOD_VOLUME_ID", "RUNPOD_GPU_COUNT")
_COLAB_ENV = ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION")


class ColabProvider(ComputeProvider):
    """Connect compute to a Colab notebook's Drive and upload paths."""
    name = "colab"

    def __init__(
        self, *, mount_path: str | Path = "/content/drive", upload_root: str | Path = "/content",
        storage: StorageProvider | None = None,
    ) -> None:
        """Initialize the Colab provider.

        Args:
            mount_path: Mount point for Google Drive.
            upload_root: Directory to search for uploads to the runtime.
            storage: Optional explicit adapter that takes precedence over the paths.
        """
        super().__init__(storage if storage is not None else ColabStorage(mount_path, upload_root))


class KaggleProvider(ComputeProvider):
    """Connect compute to a Kaggle notebook's attached inputs and writable output."""
    name = "kaggle"

    def __init__(
        self, *, input_root: str | Path = "/kaggle/input",
        output_root: str | Path = "/kaggle/working", storage: StorageProvider | None = None,
    ) -> None:
        """Initialize the Kaggle provider.

        Args:
            input_root: Directory for attached read-only inputs.
            output_root: Writable directory for notebook outputs.
            storage: Optional explicit adapter that takes precedence over the paths.
        """
        super().__init__(storage if storage is not None else KaggleStorage(input_root, output_root))


def detect_provider() -> str:
    """Use host evidence, not the mere presence of an importable Colab package."""
    if any(os.environ.get(key) for key in _RUNPOD_ENV):
        return "runpod"
    if (os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
            or (Path("/kaggle/input").is_dir() and Path("/kaggle/working").is_dir())):
        return "kaggle"
    if (any(os.environ.get(key) for key in _COLAB_ENV)
            or Path("/var/colab/hostname").is_file()):
        return "colab"
    return "local"


_PROVIDERS: dict[str, Callable[..., ComputeProvider]] = {
    "colab": ColabProvider,
    "kaggle": KaggleProvider,
    "runpod": RunpodProvider,
    "local": LocalProvider,
}


def resolve_provider(
    name: str | ComputeProvider = "auto", **options: str | Path | StorageProvider | None
) -> ComputeProvider:
    """Select a provider. Call prepare on the result to access its storage.

    Args:
        name: Provider instance or name. The default detects the current host.
        **options: Path or storage overrides for the selected provider constructor.
    """
    if isinstance(name, ComputeProvider):
        if options:
            raise ValueError("Configure an explicit provider instance in its constructor.")
        return name
    if not isinstance(name, str):
        raise TypeError("Provider must be a name or a ComputeProvider instance.")
    selected = detect_provider() if name.casefold() == "auto" else name.casefold()
    if selected not in _PROVIDERS:
        raise ValueError("Provider must be auto, colab, kaggle, runpod, or local.")
    return _PROVIDERS[selected](**options)

"""Compute-provider ABC, concrete host adapters, and a side-effect-free resolver."""
from abc import ABC, abstractmethod
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from typing import Mapping

from .dependencies import ensure_dependencies
from .storage import ColabStorage, KaggleStorage, LocalStorage, RunpodStorage, StorageProvider
from .torch_support import GPURequirement, TorchContext, configure_torch
from .workspace import Workspace


class ComputeProvider(ABC):
    """Adapt the current notebook runtime; models depend only on the returned paths/device.

    Storage is composed rather than inherited, so another storage adapter can
    be supplied without changing scientific code. Constructors and resolution
    do not authenticate, mount, install packages, or allocate cloud resources.
    """
    protected_packages: tuple[str, ...] = ()

    def __init__(self, storage: StorageProvider):
        self.storage = storage
        self.compute: TorchContext | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable provider key for configuration and provenance."""

    def prepare(self) -> "ComputeProvider":
        self.storage.prepare()
        return self

    def ensure_dependencies(self, packages: Mapping[str, str], **options) -> None:
        ensure_dependencies(packages, protected_packages=self.protected_packages, **options)

    def configure_torch(self, *, gpu_requirements: Mapping[str, GPURequirement] | None = None,
                        **options) -> TorchContext:
        self.compute = configure_torch((gpu_requirements or {}).get(self.name), **options)
        return self.compute

    def open_workspace(self, project: str, *, backup_name: str | None = None,
                       **options) -> Workspace:
        return Workspace.open(self.storage.layout(project, backup_name), self.storage.info,
                              project, **options)

    def record_session(self, workspace: Workspace, *, packages: tuple[str, ...] = ()) -> Path:
        """Store provenance separately from scientific experiment fingerprints."""
        versions = {}
        for package in packages:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        now = datetime.now(timezone.utc)
        record = {"time_utc": now.isoformat(), "provider": self.name,
                  "device": str(self.compute.device) if self.compute else None,
                  "gpu": self.compute.gpu if self.compute else None,
                  "storage": self.storage.info.as_dict(), "python": sys.version.split()[0],
                  "work_root": str(workspace.output_root), "reference_root": str(workspace.reference_root),
                  "packages": versions}
        path = workspace.output_dir("runtime_sessions") / f"{now:%Y%m%dT%H%M%S_%fZ}.json"
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path


class RunpodProvider(ComputeProvider):
    name = "runpod"
    protected_packages = ("torch",)

    def __init__(self, *, volume_path: str | Path | None = None,
                 storage: StorageProvider | None = None):
        super().__init__(storage if storage is not None else RunpodStorage(volume_path))

    def prepare(self) -> "RunpodProvider":
        super().prepare()
        os.environ["PIP_CACHE_DIR"] = str(self.storage.root / ".cache" / "pip")
        return self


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


class LocalProvider(ComputeProvider):
    name = "local"

    def __init__(self, *, root: str | Path | None = None, project_directory: str | None = None,
                 storage: StorageProvider | None = None):
        super().__init__(storage if storage is not None else LocalStorage(root, project_directory))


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

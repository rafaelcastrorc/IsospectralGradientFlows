"""Compute and storage orchestration for Python experiments."""
from abc import ABC, abstractmethod
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from typing import Mapping

from .dependencies import ensure_dependencies
from .storage import LocalStorage, RunpodStorage, StorageProvider
from .torch_support import GPURequirement, TorchContext, configure_torch
from .workspace import Workspace


class ComputeProvider(ABC):
    """Configure a device and workspace for an experiment.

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


class LocalProvider(ComputeProvider):
    name = "local"

    def __init__(self, *, root: str | Path | None = None, project_directory: str | None = None,
                 storage: StorageProvider | None = None):
        super().__init__(storage if storage is not None else LocalStorage(root, project_directory))

"""Compute providers for Python experiments: device setup, storage preparation and workspaces."""
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from .dependencies import ensure_dependencies
from .storage import LocalStorage, RunpodStorage, StorageProvider
from .torch_support import (
    DEFAULT_CPU_THREADS,
    DEFAULT_CUDA_SOLVE_SHAPES,
    CudaSolveShape,
    GPURequirement,
    TorchContext,
    configure_torch,
)
from .workspace import DEFAULT_OUTPUT_NAME, Workspace


class ComputeProvider(ABC):
    """Configure a device and workspace for an experiment.

    Storage is composed rather than inherited, so another storage adapter can
    be supplied without changing scientific code. Constructors and resolution
    do not authenticate, mount, install packages, or allocate cloud resources.
    """
    protected_packages: tuple[str, ...] = ()

    def __init__(self, storage: StorageProvider) -> None:
        """Compose the compute provider with its storage adapter."""
        self.storage = storage
        self.compute: TorchContext | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable provider key for configuration and provenance."""

    def prepare(self) -> "ComputeProvider":
        """Prepare the provider's storage for workspace access."""
        self.storage.prepare()
        return self

    def ensure_dependencies(
        self,
        packages: Mapping[str, str],
        *,
        minimum_major_versions: Mapping[str, int] | None = None,
        upgrade_companions: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        """Install scientific dependencies subject to provider policy.

        Args:
            packages: Map from Python import names to pip requirements.
            minimum_major_versions: Optional minimum major version by import name.
            upgrade_companions: Related requirements to install when applying a version floor.
        """
        ensure_dependencies(
            packages,
            minimum_major_versions=minimum_major_versions,
            upgrade_companions=upgrade_companions,
            protected_packages=self.protected_packages,
        )

    def configure_torch(
        self,
        *,
        gpu_requirements: Mapping[str, GPURequirement] | None = None,
        check_cuda: bool = False,
        allow_tf32: bool = False,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        cuda_solve_shapes: Iterable[CudaSolveShape] = DEFAULT_CUDA_SOLVE_SHAPES,
    ) -> TorchContext:
        """Configure and retain the PyTorch context for this provider.

        Args:
            gpu_requirements: Optional hardware constraints keyed by provider name.
            check_cuda: Run CUDA forward and backward checks when CUDA is selected.
            allow_tf32: Allow TF32 for CUDA matrix products and convolutions.
            cpu_threads: Maximum CPU threads, capped by host capacity.
            cuda_solve_shapes: Batch and matrix sizes to use in the CUDA solve check.
        """
        self.compute = configure_torch(
            (gpu_requirements or {}).get(self.name),
            check_cuda=check_cuda,
            allow_tf32=allow_tf32,
            cpu_threads=cpu_threads,
            cuda_solve_shapes=cuda_solve_shapes,
            previous_context=self.compute,
        )
        return self.compute

    def open_workspace(
        self,
        project: str,
        *,
        backup_name: str | None = None,
        output_name: str = DEFAULT_OUTPUT_NAME,
        reference: str | Path | None = None,
        required_reference: str | Path | None = None,
        optional_reference: str | Path | None = None,
        protected_reference_dirs: tuple[str, ...] = (),
        archive_dirs: tuple[str, ...] = (),
        archive_name: str | None = None,
    ) -> Workspace:
        """Open an experiment workspace on the prepared storage provider.

        Args:
            project: Project name for saved files and automatic reference discovery.
            backup_name: Backup directory name. None uses the provider's project default.
            output_name: Directory for saved experiment outputs inside the workspace.
            reference: Explicit reference directory or ZIP. None enables discovery.
            required_reference: Relative file path that must exist in the reference.
            optional_reference: Relative marker for discovery when a reference is optional.
                Supply at most one of the two marker arguments.
            protected_reference_dirs: Relative reference directories reserved for inputs.
            archive_dirs: Top-level directories to restore and back up. Empty selects all.
            archive_name: File name, without .zip, of the archive that discovery looks for.
                None looks for <project>.zip.
        """
        return Workspace.open(
            self.storage.layout(project, backup_name), self.storage.info, project,
            output_name=output_name, reference=reference, required_reference=required_reference,
            optional_reference=optional_reference,
            protected_reference_dirs=protected_reference_dirs,
            archive_dirs=archive_dirs, archive_name=archive_name,
        )

    def record_session(self, workspace: Workspace, *, packages: tuple[str, ...] = ()) -> Path:
        """Store runtime provenance separately from scientific experiment fingerprints.

        Args:
            workspace: Workspace where the session record is saved.
            packages: Distribution names whose installed versions should be recorded.
        """
        versions: dict[str, str | None] = {}
        for package in packages:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        now = datetime.now(timezone.utc)
        record = {
            "time_utc": now.isoformat(),
            "provider": self.name,
            "device": str(self.compute.device) if self.compute else None,
            "gpu": self.compute.gpu if self.compute else None,
            "storage": self.storage.info.as_dict(),
            "python": sys.version.split()[0],
            "work_root": str(workspace.output_root),
            "reference_root": str(workspace.reference_root),
            "packages": versions,
        }
        path = workspace.output_dir("runtime_sessions") / f"{now:%Y%m%dT%H%M%S_%fZ}.json"
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path


class RunpodProvider(ComputeProvider):
    """Run an experiment on a Runpod Pod with persistent storage."""
    name = "runpod"
    protected_packages = ("torch",)

    def __init__(self, *, volume_path: str | Path | None = None,
                 storage: StorageProvider | None = None) -> None:
        """Initialize the Runpod provider.

        Args:
            volume_path: Network volume mount. None uses the Runpod storage default.
            storage: Optional explicit adapter that takes precedence over volume_path.
        """
        super().__init__(storage if storage is not None else RunpodStorage(volume_path))

    def prepare(self) -> "RunpodProvider":
        """Prepare storage and direct the pip cache to the persistent volume."""
        super().prepare()
        os.environ["PIP_CACHE_DIR"] = str(self.storage.root / ".cache" / "pip")
        return self


class LocalProvider(ComputeProvider):
    """Run an experiment on a user-selected local filesystem."""
    name = "local"

    def __init__(
        self, *, root: str | Path | None = None, project_directory: str | None = None,
        storage: StorageProvider | None = None,
    ) -> None:
        """Initialize the local provider.

        Args:
            root: Writable directory. None uses the current working directory.
            project_directory: Existing directory name to use for project outputs.
            storage: Optional explicit adapter that takes precedence over the paths.
        """
        super().__init__(storage if storage is not None else LocalStorage(root, project_directory))

"""Storage contracts and persistence for local and Runpod experiments.

Constructing an adapter never mounts a service or writes a file. Call prepare()
explicitly. A local path is not, by itself, evidence of durable storage.
"""
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import TypedDict

_WRITE_PROBE_BYTES = b"notebook-storage-check"
_EPHEMERAL_FILESYSTEMS = frozenset({"overlay", "tmpfs", "ramfs"})


def safe_name(value: str) -> str:
    """Accept a single directory/archive component, never a path expression."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(
            "Names must start with a letter/digit and contain only letters, digits, _, -, or ."
        )
    return value


def contained(path: Path, root: Path) -> Path:
    """Resolve symlinks and reject writes outside a provider's declared root."""
    path, root = Path(path).expanduser().resolve(), Path(root).expanduser().resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Path must remain inside {root}: {path}")
    return path


def write_probe(root: Path) -> None:
    """Check a writable mount without leaving a file behind, even on failure."""
    probe = None
    try:
        with NamedTemporaryFile(
            mode="w+b", dir=root, prefix=".notebook_write_check_", delete=False
        ) as handle:
            probe = Path(handle.name)
            handle.write(_WRITE_PROBE_BYTES)
            handle.flush()
            os.fsync(handle.fileno())
        if probe.read_bytes() != _WRITE_PROBE_BYTES:
            raise OSError(f"Storage read-back failed at {root}.")
    finally:
        if probe is not None:
            probe.unlink(missing_ok=True)


class MountInfo(TypedDict):
    """The mount point and filesystem name from Linux mount information."""

    mount: str
    filesystem: str


def mounted_filesystem(path: Path) -> MountInfo | None:
    """Return the most specific Linux mount covering path, decoding mount escapes."""
    path = Path(path).resolve()
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        return None
    candidates: list[MountInfo] = []
    for line in mountinfo.read_text().splitlines():
        before, separator, after = line.partition(" - ")
        fields, filesystem = before.split(), after.split()
        if not separator or len(fields) < 5 or len(filesystem) < 2:
            continue
        decoded = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields[4])
        mount = Path(decoded).resolve()
        if mount == path or mount in path.parents:
            candidates.append({"mount": str(mount), "filesystem": filesystem[0]})
    return max(candidates, key=lambda item: len(Path(item["mount"]).parts), default=None)


@dataclass(frozen=True)
class StorageInfo:
    """Describe the storage location and its retention policy."""
    kind: str
    writable_root: str
    retention: str
    details: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """Convert the metadata into a record for JSON persistence."""
        return asdict(self)


@dataclass(frozen=True)
class StorageLayout:
    """Resolved writable, backup, and input paths for a project."""

    writable_root: Path
    project_root: Path
    backup_root: Path
    input_roots: tuple[Path, ...]
    recursive_inputs: bool = False


class StorageProvider(ABC):
    """Resolve and prepare the writable root, backup and input paths for a host."""

    def __init__(self, root: str | Path) -> None:
        """Resolve the provider's writable root."""
        self.root = Path(root).expanduser().resolve()
        self._info: StorageInfo | None = None

    @abstractmethod
    def prepare(self) -> StorageInfo:
        """Authenticate/mount if necessary, then verify the writable root."""

    @property
    def info(self) -> StorageInfo:
        """Return the retention metadata from a successful preparation."""
        return self._require_prepared()

    def _require_prepared(self) -> StorageInfo:
        if self._info is None:
            raise RuntimeError("Call provider.prepare() before opening a workspace.")
        return self._info

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        """Resolve the workspace and backup paths for a project.

        Args:
            project: Project directory name.
            backup_name: Backup directory name, defaulting to <project>_backups.
        """
        self._require_prepared()
        project = safe_name(project)
        backup_name = safe_name(backup_name or f"{project}_backups")
        return StorageLayout(self.root, contained(self.root / project, self.root),
                             contained(self.root / backup_name, self.root), (self.root,))


class RunpodStorage(StorageProvider):
    """A Runpod network volume, independent of the Pod's disposable filesystem."""

    def __init__(self, volume_path: str | Path | None = None) -> None:
        """Use the provided mount or the configured Runpod volume path."""
        super().__init__(volume_path or os.environ.get("GI_VOLUME_PATH", "/workspace"))

    def prepare(self) -> StorageInfo:
        """Verify the attached volume before enabling persistent writes."""
        volume_id = os.environ.get("RUNPOD_VOLUME_ID", "").strip()
        if not volume_id:
            raise RuntimeError("No Runpod network volume detected (RUNPOD_VOLUME_ID is missing). "
                               "Attach a network volume when deploying the Pod; an ordinary Pod "
                               "volume disk does not survive Pod deletion.")
        mount = mounted_filesystem(self.root)
        if (not self.root.is_dir() or mount is None or Path(mount["mount"]) != self.root
                or mount["filesystem"] in _EPHEMERAL_FILESYSTEMS):
            raise RuntimeError(f"{self.root} is not a verified mounted volume. "
                               "Set volume_path to the actual network-volume mount.")
        write_probe(self.root)
        self._info = StorageInfo("network_volume", str(self.root),
            "Saved files survive Pod replacement when you reattach this same network volume. "
            "Keep the volume and its storage funded.", {**mount, "volume_id": volume_id})
        return self._info


class LocalStorage(StorageProvider):
    """User-controlled local disk for Python experiments."""

    def __init__(
        self, root: str | Path | None = None, project_directory: str | None = None
    ) -> None:
        """Use a local working directory and, optionally, an existing project directory.

        Args:
            root: Writable directory. None uses the current working directory.
            project_directory: Name of an existing directory whose output paths must stay
                unchanged; the notebook uses runs/ on local Jupyter.
        """
        super().__init__(Path.cwd() if root is None else root)
        self.project_directory = (
            safe_name(project_directory) if project_directory is not None else None
        )

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        """Resolve the layout, writing project outputs to `project_directory` when it is set."""
        layout = super().layout(project, backup_name)
        if self.project_directory is None:
            return layout
        # Keep output paths used by an existing project while discovering its archive by name.
        project_root = contained(self.root / self.project_directory, self.root)
        return StorageLayout(
            layout.writable_root, project_root, layout.backup_root, layout.input_roots
        )

    def prepare(self) -> StorageInfo:
        """Create the working directory and verify that it accepts writes."""
        self.root.mkdir(parents=True, exist_ok=True)
        write_probe(self.root)
        self._info = StorageInfo(
            "local_disk", str(self.root),
            "Files are saved on this filesystem. Its backup and retention policy is your "
            "responsibility.",
        )
        return self._info

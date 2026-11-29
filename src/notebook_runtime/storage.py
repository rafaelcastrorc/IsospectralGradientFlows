"""Storage contracts and the lifecycle guarantees of each notebook host.

Constructing an adapter never mounts a service or writes a file. Call prepare()
explicitly. A local path is not, by itself, evidence of durable storage.
"""
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import importlib
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


def safe_name(value: str) -> str:
    """Accept a single directory/archive component, never a path expression."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Names must start with a letter/digit and contain only letters, digits, _, -, or .")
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
        with NamedTemporaryFile(mode="w+b", dir=root, prefix=".notebook_write_check_", delete=False) as handle:
            probe = Path(handle.name)
            handle.write(b"notebook-storage-check")
            handle.flush()
            os.fsync(handle.fileno())
        if probe.read_bytes() != b"notebook-storage-check":
            raise OSError(f"Storage read-back failed at {root}.")
    finally:
        if probe is not None:
            probe.unlink(missing_ok=True)


def mounted_filesystem(path: Path) -> dict | None:
    """Return the most specific Linux mount covering path, decoding mount escapes."""
    path = Path(path).resolve()
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        return None
    candidates = []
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
    """Describe retention precisely; notebook output is not a permanent mount."""
    kind: str
    writable_root: str
    retention: str
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StorageLayout:
    writable_root: Path
    project_root: Path
    backup_root: Path
    input_roots: tuple[Path, ...]
    recursive_inputs: bool = False


class StorageProvider(ABC):
    """Provide paths and retention rules; never alter a model or checkpoint format."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self._info: StorageInfo | None = None

    @abstractmethod
    def prepare(self) -> StorageInfo:
        """Authenticate/mount if necessary, then verify the writable root."""

    @property
    def info(self) -> StorageInfo:
        if self._info is None:
            raise RuntimeError("Call provider.prepare() before opening a workspace.")
        return self._info

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        self.info
        project = safe_name(project)
        backup_name = safe_name(backup_name or f"{project}_backups")
        return StorageLayout(self.root, contained(self.root / project, self.root),
                             contained(self.root / backup_name, self.root), (self.root,))


class RunpodStorage(StorageProvider):
    """A Runpod network volume, independent of the Pod's disposable filesystem."""

    def __init__(self, volume_path: str | Path | None = None):
        super().__init__(volume_path or os.environ.get("GI_VOLUME_PATH", "/workspace"))

    def prepare(self) -> StorageInfo:
        volume_id = os.environ.get("RUNPOD_VOLUME_ID", "").strip()
        if not volume_id:
            raise RuntimeError("No Runpod network volume detected (RUNPOD_VOLUME_ID is missing). "
                               "Attach a network volume when deploying the Pod; an ordinary Pod "
                               "volume disk does not survive Pod deletion.")
        mount = mounted_filesystem(self.root)
        if (not self.root.is_dir() or mount is None or Path(mount["mount"]) != self.root
                or mount["filesystem"] in {"overlay", "tmpfs", "ramfs"}):
            raise RuntimeError(f"{self.root} is not a verified mounted volume. "
                               "Set volume_path to the actual network-volume mount.")
        write_probe(self.root)
        self._info = StorageInfo("network_volume", str(self.root),
            "Saved files survive Pod replacement when you reattach this same network volume. "
            "Keep the volume and its storage funded.", {**mount, "volume_id": volume_id})
        return self._info


class ColabStorage(StorageProvider):
    """Google Drive for managed Colab; mounting is delayed until prepare()."""

    def __init__(self, mount_path: str | Path = "/content/drive",
                 upload_root: str | Path = "/content"):
        self.mount_path = Path(mount_path).expanduser().resolve()
        self.upload_root = Path(upload_root).expanduser().resolve()
        super().__init__(self.mount_path / "MyDrive")

    def prepare(self) -> StorageInfo:
        drive = importlib.import_module("google.colab.drive")
        drive.mount(str(self.mount_path))
        if not self.root.is_dir():
            raise RuntimeError(f"Google Drive did not expose {self.root}.")
        write_probe(self.root)
        self._info = StorageInfo("google_drive", str(self.root),
            "Project files are saved to Google Drive. A fresh Colab VM still needs the library "
            "installation cell; runtime files and installed packages are separate from the notebook.")
        return self._info

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        layout = super().layout(project, backup_name)
        return StorageLayout(layout.writable_root, layout.project_root, layout.backup_root,
                             (self.root, self.upload_root))


class KaggleStorage(StorageProvider):
    """Read attached inputs; write notebook outputs without promising permanent disk."""

    def __init__(self, input_root: str | Path = "/kaggle/input",
                 output_root: str | Path = "/kaggle/working"):
        self.input_root = Path(input_root).expanduser().resolve()
        super().__init__(output_root)
        if self.root == self.input_root or self.input_root in self.root.parents:
            raise ValueError("Kaggle outputs cannot be written inside its read-only input tree.")

    def prepare(self) -> StorageInfo:
        self.root.mkdir(parents=True, exist_ok=True)
        write_probe(self.root)
        self._info = StorageInfo("notebook_output", str(self.root),
            "Save a Kaggle notebook version with outputs, or download them, to retain results "
            "across sessions. Save & Run All uses a fresh session. Attach previous outputs as "
            "inputs when resuming in a new session.")
        return self._info

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        self.info
        safe_name(project)
        backup_name = safe_name(backup_name or f"{project}_backups")
        # Kaggle already provides one output root per notebook. Keep existing output paths.
        return StorageLayout(self.root, self.root, contained(self.root / backup_name, self.root),
                             (self.input_root,), recursive_inputs=True)


class LocalStorage(StorageProvider):
    """User-controlled local disk, useful for development and other Jupyter hosts."""

    def __init__(self, root: str | Path | None = None, project_directory: str | None = None):
        super().__init__(Path.cwd() if root is None else root)
        self.project_directory = safe_name(project_directory) if project_directory is not None else None

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        layout = super().layout(project, backup_name)
        if self.project_directory is None:
            return layout
        # Keep output paths used by an existing project while discovering its archive by name.
        return StorageLayout(layout.writable_root, contained(self.root / self.project_directory, self.root),
                             layout.backup_root, layout.input_roots)

    def prepare(self) -> StorageInfo:
        self.root.mkdir(parents=True, exist_ok=True)
        write_probe(self.root)
        self._info = StorageInfo("local_disk", str(self.root),
            "Files are saved on this filesystem. Its backup and retention policy is your responsibility.")
        return self._info

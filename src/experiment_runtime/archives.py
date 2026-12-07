"""Portable project archives, with non-overwriting and atomic file restoration."""
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .storage import contained, safe_name

_PENDING_RESTORE = ".notebook_restore_pending"
_COPY_BUFFER_BYTES = 1024**2
_DISK_RESERVE_BYTES = 64 * _COPY_BUFFER_BYTES
_SKIP_BACKUP_DIRS = frozenset({".ipynb_checkpoints", "__pycache__"})


def _pending_marker(destination: Path, archive_name: str) -> Path:
    # One marker per archive name: several archives restore into one project folder, and
    # an interrupted restore of one must neither block nor hide the others.
    return destination / f"{_PENDING_RESTORE}.{safe_name(archive_name)}"


def convert_unnamed_marker(destination: Path, project: str) -> None:
    """Name the marker that runtimes before 0.4.0 wrote for an interrupted restore.

    Those runtimes restored only the project archive and wrote one unnamed marker, so
    an unnamed marker belongs to the project archive.

    Args:
        destination: Project folder that receives restored files.
        project: Project name, which is also the default archive name.
    """
    unnamed = destination / _PENDING_RESTORE
    if unnamed.is_symlink():
        raise ValueError(f"Restore marker must be a regular file: {unnamed}")
    if unnamed.exists():
        unnamed.replace(_pending_marker(destination, project))


def pending_restore(destination: Path, archive_name: str) -> Path | None:
    """Return the source of a restore of the named archive that has yet to finish.

    Args:
        destination: Project folder that receives restored files.
        archive_name: Name of the archive, without .zip, as `Workspace.open` uses it.
    """
    marker = _pending_marker(destination, archive_name)
    if marker.is_symlink():
        raise ValueError(f"Restore marker must be a regular file: {marker}")
    if marker.exists():
        return Path(os.fsdecode(marker.read_bytes()))
    return None


def _restore_target(target: Path, destination: Path) -> Path:
    """Check that an archive target stays in place when symlinks are resolved."""
    if contained(target, destination) != target:
        raise ValueError(f"Existing symlinks cannot redirect archive files: {target}")
    return target


@dataclass(frozen=True)
class RestoreResult:
    """Counts of published and existing files for a completed restore."""

    restored: int
    existing: int
    destination: Path


def restore_archive(
    archive_path: str | Path,
    destination: str | Path,
    *,
    project: str,
    writable_root: str | Path,
    required_relative: str | Path | None = None,
    directories: tuple[str, ...] = (),
    archive_name: str | None = None,
) -> RestoreResult:
    """Restore <project>/... files without replacing any file already present.

    Each new file is staged beside its destination and renamed after a complete
    CRC-checked read. Retrying an interrupted import keeps completed files. Run
    only one importer/training writer for a destination at a time.

    Args:
        archive_path: Source ZIP containing a directory named for the project.
        destination: Local directory that will receive the project's files.
        project: Single directory name at the root of the ZIP.
        writable_root: Root that must contain the destination.
        required_relative: Optional relative file path that the ZIP must contain.
        directories: Top-level directory names to restore. Empty selects all.
        archive_name: Name under which an interrupted restore is recorded, so that
            discovery of the same archive resumes it. None uses the project name.
    """
    project = safe_name(project)
    directories = tuple(safe_name(name) for name in directories)
    archive_path = Path(archive_path).expanduser().resolve()
    destination = contained(Path(destination), Path(writable_root))
    destination.mkdir(parents=True, exist_ok=True)
    marker = _pending_marker(destination, archive_name if archive_name is not None else project)
    restored = existing = 0
    with ZipFile(archive_path) as archive:
        planned: list[tuple[ZipInfo, Path]] = []
        targets: set[Path] = set()
        parent_dirs: set[Path] = set()
        for item in archive.infolist():
            member = PurePosixPath(item.filename)
            if not member.parts or member.parts[0] == "__MACOSX":
                continue
            if (member.is_absolute() or ".." in member.parts or "\\" in item.filename
                    or member.parts[0] != project):
                raise ValueError(f"Unexpected archive path: {item.filename}")
            if len(member.parts) > 1 and member.parts[1].startswith(_PENDING_RESTORE):
                raise ValueError(f"Reserved archive path: {item.filename}")
            if any(part.startswith("._") or part == ".DS_Store" for part in member.parts):
                continue
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Archive symlinks are not supported: {item.filename}")
            if item.is_dir():
                continue
            relative = member.relative_to(project)
            if directories and relative.parts and relative.parts[0] not in directories:
                continue
            target = _restore_target(destination / Path(*relative.parts), destination)
            if target == destination:
                raise ValueError(f"Expected a file below the archive root: {item.filename}")
            if target in targets:
                raise ValueError(f"Duplicate archive entry: {item.filename}")
            targets.add(target)
            parent_dirs.update(destination / parent for parent in Path(*relative.parts).parents)
            planned.append((item, target))
        # A file cannot become an ancestor of another entry. Check the complete
        # layout before recording or publishing any part of the restore.
        conflicts = targets & parent_dirs
        if conflicts:
            raise ValueError(f"Archive has both a file and directory at {min(conflicts)}")
        for directory in sorted(parent_dirs - {destination}):
            if directory.exists() and not directory.is_dir():
                raise FileExistsError(f"Expected a directory at {directory}.")
        if required_relative is not None:
            required = Path(required_relative)
            if destination / required not in targets:
                raise FileNotFoundError(f"Missing {project}/{required} in {archive_path}.")
        required_space = 0
        for item, target in planned:
            if target.exists():
                if not target.is_file():
                    raise FileExistsError(f"Expected a file at {target}.")
            else:
                required_space += item.file_size
        if shutil.disk_usage(destination).free < required_space + _DISK_RESERVE_BYTES:
            raise OSError("Not enough free space to restore the project archive.")
        # Record the source before publishing files. A reference marker like data.pkl
        # may already be present while weights or training checkpoints are still missing.
        with NamedTemporaryFile(dir=destination, prefix=".notebook_import_",
                                suffix=".tmp", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with temporary.open("wb") as handle:
                handle.write(os.fsencode(archive_path))
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(marker)
        finally:
            temporary.unlink(missing_ok=True)
        for item, target in planned:
            # Recheck containment immediately before writing, including existing symlinks.
            _restore_target(target, destination)
            if target.exists():
                if not target.is_file():
                    raise FileExistsError(f"Expected a file at {target}.")
                existing += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, prefix=".notebook_import_",
                                    suffix=".tmp", delete=False) as temp:
                temporary = Path(temp.name)
            try:
                with archive.open(item) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=_COPY_BUFFER_BYTES)
                    dst.flush()
                    os.fsync(dst.fileno())
                if not target.exists():
                    temporary.replace(target)
                    restored += 1
                else:
                    existing += 1
            finally:
                temporary.unlink(missing_ok=True)
    marker.unlink()
    return RestoreResult(restored, existing, destination)


def export_archive(
    sources: tuple[Path, ...],
    backup_root: Path,
    *,
    project: str,
    writable_root: Path,
    directories: tuple[str, ...] = (),
    protected_reference_dirs: tuple[Path, ...] = (),
) -> Path:
    """Snapshot saved files after training has stopped writing.

    Sources are overlaid in order so current outputs take precedence. The first
    source supplies protected reference directories. Exclude the backup directory
    itself and never traverse symlinks.

    Args:
        sources: Ordered source roots. The first supplies protected references.
        backup_root: Directory where the archive will be saved.
        project: Single directory name at the root of the ZIP.
        writable_root: Root that must contain the backup directory.
        directories: Top-level directory names to include. Empty selects all.
        protected_reference_dirs: Relative directories owned by the first source.
    """
    project = safe_name(project)
    directories = tuple(safe_name(name) for name in directories)
    backup_root = contained(backup_root, writable_root)
    roots = tuple(dict.fromkeys(Path(root).resolve() for root in sources))
    for root in roots:
        if root == backup_root or backup_root in root.parents:
            raise ValueError("A backup directory cannot contain its own source tree.")
    backup_root.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for index, root in enumerate(roots):
        # An old restore inside the writable project may refer to different inputs.
        excluded = protected_reference_dirs if index else ()
        for directory, dirs, names in os.walk(root, followlinks=False):
            directory = Path(directory)
            relative_dir = directory.relative_to(root)
            # Some hosts use the entire notebook output directory as the project root.
            if directories and directory == root:
                dirs[:] = [name for name in dirs if name in directories]
                names = []
            dirs[:] = sorted(name for name in dirs
                if name not in _SKIP_BACKUP_DIRS
                and relative_dir / name not in excluded
                and not (directory / name).is_symlink()
                and (directory / name).resolve() != backup_root)
            for name in sorted(names):
                path = directory / name
                if (path.is_symlink() or not path.is_file() or path.suffix == ".tmp"
                        or relative_dir / name in excluded
                        or name.startswith(_PENDING_RESTORE)
                        or path.name.startswith("._") or path.name == ".DS_Store"):
                    continue
                contained(path, root)
                files[(relative_dir / name).as_posix()] = path
    if not files:
        raise FileNotFoundError("No saved project files to back up.")
    required_space = sum(path.stat().st_size for path in files.values()) + _DISK_RESERVE_BYTES
    if shutil.disk_usage(backup_root).free < required_space:
        raise OSError("Not enough free space for an additional project ZIP.")
    archive_path = backup_root / f"{project}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}.zip"
    temporary = archive_path.with_suffix(".zip.tmp")
    try:
        with ZipFile(
            temporary, "w", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True
        ) as archive:
            for relative, path in sorted(files.items()):
                archive.write(path, arcname=str(PurePosixPath(project) / relative))
        temporary.replace(archive_path)
    finally:
        temporary.unlink(missing_ok=True)
    return archive_path

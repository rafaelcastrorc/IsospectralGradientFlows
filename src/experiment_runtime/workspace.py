"""Provider-independent reference discovery, output paths, and project backup."""
from dataclasses import dataclass
from pathlib import Path

from .archives import (
    RestoreResult, convert_unnamed_marker, export_archive, pending_restore, restore_archive,
)
from .storage import StorageInfo, StorageLayout, contained, safe_name

DEFAULT_OUTPUT_NAME = "experiments"


def _relative(value: str | Path) -> Path:
    path = Path(value)
    # A backslash in a string is refused on every platform; a Path on Windows prints with them.
    if (path.is_absolute() or path.drive or ".." in path.parts or not path.parts
            or (not isinstance(value, Path) and "\\" in value)):
        raise ValueError(f"Expected a relative path inside the project: {value}")
    return path


def _output_root(
    output: Path, writable: Path, reference: Path, protected_dirs: tuple[Path, ...]
) -> Path:
    root = contained(output, writable)
    for relative in protected_dirs:
        protected = (reference / relative).resolve()
        if root == protected or protected in root.parents or root in protected.parents:
            raise ValueError("The output workspace overlaps protected reference files.")
    return root


def _find_reference(layout: StorageLayout, project: str, marker: Path | None, *,
                    required: bool, archive_name: str) -> Path:
    interrupted = pending_restore(layout.project_root, archive_name)
    if interrupted is not None:
        if not interrupted.is_file():
            raise FileNotFoundError(
                f"An interrupted restore needs {interrupted}. "
                "Make it available again or set reference explicitly to the ZIP."
            )
        return interrupted
    # A restored project takes precedence over its original ZIP on subsequent runs.
    if marker is not None and (layout.project_root / marker).is_file():
        return layout.project_root
    folders: set[Path] = set()
    archives: set[Path] = set()
    for root in layout.input_roots:
        if not root.is_dir():
            continue
        if layout.recursive_inputs:
            if marker is not None:
                for path in root.rglob(marker.name):
                    if (path.is_file() and "__MACOSX" not in path.parts
                            and path.parts[-len(marker.parts):] == marker.parts):
                        folders.add(path.parents[len(marker.parts) - 1].resolve())
            else:
                folders.update(path.resolve() for path in root.rglob(project) if path.is_dir())
            archives.update(
                path.resolve() for path in root.rglob(f"{archive_name}.zip") if path.is_file()
            )
        else:
            folder, archive = root / project, root / f"{archive_name}.zip"
            if folder.is_dir() and (marker is None or (folder / marker).is_file()):
                folders.add(folder.resolve())
            if archive.is_file():
                archives.add(archive.resolve())
    # Optional references still load an existing project archive (for example,
    # frozen baselines alongside a newly generated custom dataset).
    candidates = sorted((archives or folders) if marker is None else (folders or archives))
    if len(candidates) > 1:
        raise ValueError("Multiple reference inputs found. Set reference explicitly:\n" +
                         "\n".join(map(str, candidates)))
    if not candidates:
        if not required:
            return layout.project_root
        locations = ", ".join(map(str, layout.input_roots))
        raise FileNotFoundError(
            f"Cannot find {archive_name}.zip or {project}/{marker}. "
            f"Upload/attach the input under {locations}, or set reference explicitly."
        )
    return candidates[0]


@dataclass(frozen=True)
class Workspace:
    """A writable experiment workspace with resolved reference inputs."""

    project: str
    project_root: Path
    output_root: Path
    reference_root: Path
    backup_root: Path
    writable_root: Path
    storage: StorageInfo
    protected_reference_dirs: tuple[Path, ...] = ()
    restoration: RestoreResult | None = None
    archive_dirs: tuple[str, ...] = ()

    @classmethod
    def open(
        cls,
        layout: StorageLayout,
        info: StorageInfo,
        project: str,
        *,
        output_name: str = DEFAULT_OUTPUT_NAME,
        reference: str | Path | None = None,
        required_reference: str | Path | None = None,
        optional_reference: str | Path | None = None,
        protected_reference_dirs: tuple[str, ...] = (),
        archive_dirs: tuple[str, ...] = (),
        archive_name: str | None = None,
    ) -> "Workspace":
        """Discover reference inputs and open the writable workspace.

        Args:
            layout: Provider's resolved storage locations and discovery settings.
            info: Retention metadata from a prepared storage provider.
            project: Project name used to discover input directories and ZIPs.
            output_name: Directory for saved experiment outputs inside the workspace.
            reference: Explicit reference directory or ZIP. None enables discovery.
            required_reference: Relative file path that must exist in the reference.
            optional_reference: Relative marker for discovery when a reference is optional.
                Supply at most one of the two marker arguments.
            protected_reference_dirs: Relative reference directories reserved for inputs.
            archive_dirs: Top-level directories to restore and back up. Empty selects all.
            archive_name: File name, without .zip, of the archive that discovery looks for.
                None looks for <project>.zip. Its files still sit under <project>/.
        """
        project, output_name = safe_name(project), safe_name(output_name)
        archive_name = safe_name(archive_name if archive_name is not None else project)
        required = _relative(required_reference) if required_reference is not None else None
        if required is not None and optional_reference is not None:
            raise ValueError("Use either a required or an optional reference file.")
        marker = _relative(optional_reference) if optional_reference is not None else required
        protected = tuple(_relative(value) for value in protected_reference_dirs)
        archive_dirs = tuple(safe_name(name) for name in archive_dirs)
        project_root = contained(layout.project_root, layout.writable_root)
        if project_root.is_dir():
            convert_unnamed_marker(project_root, project)
        source = (Path(reference).expanduser().resolve() if reference is not None
                  else _find_reference(layout, project, marker, required=required is not None,
                                       archive_name=archive_name))
        is_archive = source.suffix.lower() == ".zip"
        reference_root = project_root if is_archive else source
        output_root = project_root / output_name
        # A redirected output directory must be rejected before extracting the first file.
        _output_root(output_root, layout.writable_root, reference_root, protected)
        restoration = None
        if is_archive:
            restoration = restore_archive(
                source, project_root, project=project, writable_root=layout.writable_root,
                required_relative=required, directories=archive_dirs, archive_name=archive_name,
            )
        elif not source.is_dir() and (reference is not None or required is not None):
            raise FileNotFoundError(f"Reference folder does not exist: {source}")
        if required is not None and not (reference_root / required).is_file():
            raise FileNotFoundError(
                f"Required reference file is missing: {reference_root / required}"
            )
        workspace = cls(
            project, project_root, output_root, reference_root, layout.backup_root,
            layout.writable_root, info, protected, restoration, archive_dirs,
        )
        workspace.output_dir()
        return workspace

    def output_dir(self, *parts: str) -> Path:
        """Create a directory in the writable outputs.

        Args:
            *parts: Path components relative to the workspace output directory.
        """
        root = _output_root(self.output_root, self.writable_root, self.reference_root,
                            self.protected_reference_dirs)
        path = contained(root.joinpath(*parts), root)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def export_backup(self) -> Path:
        """Export references and saved outputs; call after writers have stopped."""
        return export_archive((self.reference_root, self.project_root), self.backup_root,
                              project=self.project, writable_root=self.writable_root,
                              directories=self.archive_dirs,
                              protected_reference_dirs=self.protected_reference_dirs)

    def summary(self) -> str:
        """Describe the inputs, saved outputs, and any completed restore."""
        restored = ""
        if self.restoration is not None:
            restored = (f"Archive: restored {self.restoration.restored} files. "
                        f"Kept {self.restoration.existing} existing files.\n")
        return (f"{restored}Reference inputs: {self.reference_root}\n"
                f"Saved experiments: {self.output_root}\n{self.storage.retention}")

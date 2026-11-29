"""Provider-independent reference discovery, output paths, and project backup."""
from dataclasses import dataclass
from pathlib import Path

from .archives import RestoreResult, export_archive, restore_archive
from .storage import StorageInfo, StorageLayout, contained, safe_name


def _relative(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or "\\" in str(value) or not path.parts:
        raise ValueError(f"Expected a relative path inside the project: {value}")
    return path


def _find_reference(layout: StorageLayout, project: str, marker: Path | None, *,
                    required: bool) -> Path:
    # A restored project takes precedence over its original ZIP on subsequent runs.
    if marker is not None and (layout.project_root / marker).is_file():
        return layout.project_root
    folders, archives = set(), set()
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
            archives.update(path.resolve() for path in root.rglob(f"{project}.zip") if path.is_file())
        else:
            folder, archive = root / project, root / f"{project}.zip"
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
        raise FileNotFoundError(f"Cannot find {project}.zip or {project}/{marker}. "
                                f"Upload/attach the input under {locations}, or set reference explicitly.")
    return candidates[0]


@dataclass(frozen=True)
class Workspace:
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
    def open(cls, layout: StorageLayout, info: StorageInfo, project: str, *,
             output_name: str = "experiments", reference: str | Path | None = None,
             required_reference: str | Path | None = None,
             optional_reference: str | Path | None = None,
             protected_reference_dirs: tuple[str, ...] = (),
             archive_dirs: tuple[str, ...] = ()) -> "Workspace":
        """Open a workspace and locate a reference by its required or optional marker file."""
        project, output_name = safe_name(project), safe_name(output_name)
        required = _relative(required_reference) if required_reference is not None else None
        if required is not None and optional_reference is not None:
            raise ValueError("Use either a required or an optional reference file.")
        marker = _relative(optional_reference) if optional_reference is not None else required
        protected = tuple(_relative(value) for value in protected_reference_dirs)
        archive_dirs = tuple(safe_name(name) for name in archive_dirs)
        project_root = contained(layout.project_root, layout.writable_root)
        source = (Path(reference).expanduser().resolve() if reference is not None
                  else _find_reference(layout, project, marker, required=required is not None))
        restoration = None
        if source.suffix.lower() == ".zip":
            restoration = restore_archive(source, project_root, project=project,
                writable_root=layout.writable_root, required_relative=required, directories=archive_dirs)
            reference_root = project_root
        else:
            if not source.is_dir() and (reference is not None or required is not None):
                raise FileNotFoundError(f"Reference folder does not exist: {source}")
            reference_root = source
        if required is not None and not (reference_root / required).is_file():
            raise FileNotFoundError(f"Required reference file is missing: {reference_root / required}")
        workspace = cls(project, project_root, project_root / output_name, reference_root,
                        layout.backup_root, layout.writable_root, info, protected, restoration, archive_dirs)
        workspace.output_dir()
        return workspace

    def output_dir(self, *parts: str) -> Path:
        """Create a directory within this workspace, excluding protected references."""
        root = contained(self.output_root, self.writable_root)
        for relative in self.protected_reference_dirs:
            protected = (self.reference_root / relative).resolve()
            if root == protected or protected in root.parents or root in protected.parents:
                raise ValueError("The output workspace overlaps protected reference files.")
        path = contained(root.joinpath(*parts), root)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def export_backup(self) -> Path:
        """Export references and saved outputs; call after writers have stopped."""
        return export_archive((self.reference_root, self.project_root), self.backup_root,
                              project=self.project, writable_root=self.writable_root,
                              directories=self.archive_dirs)

    def summary(self) -> str:
        restored = (f"Archive: restored {self.restoration.restored} files; "
                    f"kept {self.restoration.existing} existing files.\n") if self.restoration else ""
        return (f"{restored}Reference inputs: {self.reference_root}\n"
                f"Saved experiments: {self.output_root}\n{self.storage.retention}")

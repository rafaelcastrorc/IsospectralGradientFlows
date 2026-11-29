"""Storage adapters for Colab and Kaggle notebooks."""
import importlib
from pathlib import Path

from experiment_runtime.storage import (
    LocalStorage as LocalStorage,
    RunpodStorage as RunpodStorage,
    mounted_filesystem as mounted_filesystem,
    StorageInfo, StorageLayout, StorageProvider, contained, safe_name, write_probe,
)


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

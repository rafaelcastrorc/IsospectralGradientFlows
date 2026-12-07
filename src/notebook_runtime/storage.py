"""Storage adapters for Colab and Kaggle notebooks."""
import importlib
from pathlib import Path

# Earlier releases defined LocalStorage, RunpodStorage and mounted_filesystem here; code
# that imports them from this module keeps working.
from experiment_runtime.storage import (
    LocalStorage as LocalStorage,
    RunpodStorage as RunpodStorage,
    mounted_filesystem as mounted_filesystem,
    StorageInfo, StorageLayout, StorageProvider, write_probe,
)


class ColabStorage(StorageProvider):
    """Google Drive for managed Colab; mounting is delayed until prepare()."""

    def __init__(
        self, mount_path: str | Path = "/content/drive", upload_root: str | Path = "/content"
    ) -> None:
        """Resolve Colab's Drive mount and uploaded-file directory."""
        self.mount_path = Path(mount_path).expanduser().resolve()
        self.upload_root = Path(upload_root).expanduser().resolve()
        super().__init__(self.mount_path / "MyDrive")

    def prepare(self) -> StorageInfo:
        """Mount Google Drive and verify the writable My Drive directory."""
        drive = importlib.import_module("google.colab.drive")
        drive.mount(str(self.mount_path))
        if not self.root.is_dir():
            raise RuntimeError(f"Google Drive did not expose {self.root}.")
        write_probe(self.root)
        self._info = StorageInfo(
            "google_drive", str(self.root),
            "Project files are saved to Google Drive. Run the library installation cell "
            "in each fresh Colab runtime.",
        )
        return self._info

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        """Search for reference inputs in both Drive and runtime uploads."""
        layout = super().layout(project, backup_name)
        return StorageLayout(layout.writable_root, layout.project_root, layout.backup_root,
                             (self.root, self.upload_root))


class KaggleStorage(StorageProvider):
    """Read attached inputs; write notebook outputs without promising permanent disk."""

    def __init__(
        self, input_root: str | Path = "/kaggle/input", output_root: str | Path = "/kaggle/working"
    ) -> None:
        """Resolve the read-only input tree and writable output directory."""
        self.input_root = Path(input_root).expanduser().resolve()
        super().__init__(output_root)
        if self.root == self.input_root or self.input_root in self.root.parents:
            raise ValueError("Kaggle outputs cannot be written inside its read-only input tree.")

    def prepare(self) -> StorageInfo:
        """Verify that the Kaggle output directory accepts writes."""
        self.root.mkdir(parents=True, exist_ok=True)
        write_probe(self.root)
        self._info = StorageInfo("notebook_output", str(self.root),
            "Save a Kaggle notebook version with outputs, or download them, to retain results "
            "across sessions. Save & Run All uses a fresh session. Attach previous outputs as "
            "inputs when resuming in a new session.")
        return self._info

    def layout(self, project: str, backup_name: str | None = None) -> StorageLayout:
        """Discover attached inputs recursively; write project outputs to the output root."""
        layout = super().layout(project, backup_name)
        # Kaggle gives each notebook one output root, so the project writes there directly.
        return StorageLayout(self.root, self.root, layout.backup_root, (self.input_root,),
                             recursive_inputs=True)

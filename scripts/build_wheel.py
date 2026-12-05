"""Build the notebook's runtime wheel with its canonical declaration cells."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

from setuptools.build_meta import build_wheel

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("reference_source", ROOT / "src/gi_methods/_reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    notebook = json.loads((ROOT / reference.NOTEBOOK_NAME).read_text(encoding="utf-8"))
    cells = []
    for index, (cell_id, digest) in reference.CANONICAL_CELLS.items():
        cell = notebook["cells"][index]
        if cell["id"] != cell_id or hashlib.sha256("".join(cell["source"]).encode()).hexdigest() != digest:
            raise ValueError(f"Canonical notebook cell changed: {index}")
        cells.append(dict(cell_type="code", id=cell_id, source=cell["source"],
                          metadata={"main_index": index}))
    with tempfile.TemporaryDirectory(prefix="gi_wheel_") as directory:
        folder = Path(directory)
        for name in ("pyproject.toml", "README.md"):
            shutil.copy2(ROOT / name, folder / name)
        shutil.copytree(ROOT / "src", folder / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        payload = dict(cells=cells, metadata=dict(source_notebook=reference.NOTEBOOK_NAME,
                                                main_commit=reference.MAIN_COMMIT))
        (folder / "src/gi_methods/_reference_notebook.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        previous = Path.cwd()
        try:
            os.chdir(folder)
            name = build_wheel(str(folder / "dist"))
        finally:
            os.chdir(previous)
        target = ROOT / "dist" / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(folder / "dist" / name, target)
        print(target)


if __name__ == "__main__":
    main()

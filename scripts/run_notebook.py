#!/usr/bin/env python3
"""Execute the assignment notebook with a Linux-friendly data path.

The notebook hardcodes a Windows path for Term_Deposit_Campaign.csv. This script
patches that path in a temporary copy and optionally limits training epochs for
faster smoke tests (DEMO_EPOCHS env var, default: run notebook as written).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "DTSC13-301 Jashanveer Pabla 14075461 Ass1 (3).ipynb"
DATA_DIR = REPO_ROOT / "data"
WINDOWS_PATH = (
    r'core_path = r"C:\Users\14075461\OneDrive - Bond University\Desktop\262\Deep learning\ASS 1\DATA SET" + "\\"'
)
LINUX_PATH = f'core_path = r"{DATA_DIR}/"'


def patch_notebook(nb_path: Path, demo_epochs: int | None) -> Path:
    with nb_path.open(encoding="utf-8") as handle:
        notebook = json.load(handle)

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if WINDOWS_PATH in source:
            source = source.replace(WINDOWS_PATH, LINUX_PATH)
        if demo_epochs is not None:
            source = source.replace("epochs=40", f"epochs={demo_epochs}")
            source = source.replace("FINAL_EPOCHS = 35", f"FINAL_EPOCHS = {demo_epochs}")
        cell["source"] = [line if line.endswith("\n") else line + "\n" for line in source.splitlines()]
        if cell["source"] and not cell["source"][-1].endswith("\n"):
            cell["source"][-1] += "\n"

    patched = Path(tempfile.mkdtemp(prefix="dtsc301-nb-")) / nb_path.name
    with patched.open("w", encoding="utf-8") as handle:
        json.dump(notebook, handle)
    return patched


def main() -> int:
    if not NOTEBOOK.exists():
        print(f"Notebook not found: {NOTEBOOK}", file=sys.stderr)
        return 1
    if not (DATA_DIR / "Term_Deposit_Campaign.csv").exists():
        print(
            "Dataset missing. Run: python scripts/download_data.py",
            file=sys.stderr,
        )
        return 1

    demo_epochs_raw = os.environ.get("DEMO_EPOCHS")
    demo_epochs = int(demo_epochs_raw) if demo_epochs_raw else None
    patched = patch_notebook(NOTEBOOK, demo_epochs)

    try:
        from nbconvert.preprocessors import ExecutePreprocessor
        import nbformat

        with patched.open(encoding="utf-8") as handle:
            notebook = nbformat.read(handle, as_version=4)

        timeout = int(os.environ.get("NOTEBOOK_TIMEOUT", "7200"))
        executor = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
        executor.preprocess(notebook, {"metadata": {"path": str(REPO_ROOT)}})

        output_path = REPO_ROOT / "output" / "executed_notebook.ipynb"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            nbformat.write(notebook, handle)
        print(f"Notebook executed successfully. Output: {output_path}")
        return 0
    finally:
        shutil.rmtree(patched.parent, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

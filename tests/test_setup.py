"""Exercise preparation cells only in isolated Jupyter kernels."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from spxv2.setup_check import ROOT

for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    if len(notebook.cells) != 4 or notebook.cells[2].cell_type != "code":
        raise ValueError("Review the dry-run fixture before running expanded notebooks")
    prepared = nbformat.v4.new_notebook(cells=[notebook.cells[2]])
    NotebookClient(prepared, timeout=30, kernel_name="python3").execute(cwd=str(path.parent))
    print(path.stem, "OK", flush=True)

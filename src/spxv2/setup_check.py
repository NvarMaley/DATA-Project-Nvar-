"""Read-only checks. Never import the archived research pipeline."""
import json
import os
import shutil
from pathlib import Path
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[2]


def inventory():
    scope = json.loads((ROOT / "config/scope.json").read_text())
    archives = Path(os.environ.get("SPX_ARCHIVES", Path.home() / "Desktop/DATA"))
    sources = [archives / name for name in scope["sources"]]
    sources.extend(ROOT / "data" / name for name in scope["local"])
    return {p.name: p.stat().st_size if p.is_file() else 0 for p in sources}


def check():
    import nbformat
    from spxv2.plan_check import verify
    verify()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line.strip():
            package, expected = line.split("==")
            if version(package) != expected:
                raise RuntimeError(f"{package} expected {expected}")
    scope = json.loads((ROOT / "config/scope.json").read_text())
    if scope["market_test_open"] or scope["periods"] != {
        "development": [2010, 2019], "validation": [2020, 2022], "test": [2023, 2023]
    }:
        raise ValueError("Unexpected split or open test")
    plan = json.loads((ROOT / "config/stages.json").read_text())
    listed = set()
    checklist = (ROOT / "PROJECT_CHECKLIST.md").read_text()
    for step, spec in plan.items():
        path = ROOT / "notebooks" / (step + ".ipynb")
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        if nb.metadata["stage"] != step or not set(spec["requires"]) <= listed:
            raise ValueError(step)
        for key in spec["tasks"]:
            if "**" + key not in checklist or key not in nb.cells[0].source:
                raise ValueError((step, key))
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
        listed.add(step)
    sizes = inventory()
    missing = [name for name, size in sizes.items() if not size]
    if missing:
        raise FileNotFoundError(missing)
    print(f"{len(plan)} notebooks validated, {len(sizes)} local inputs present.")
    print(f"Free space {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB. G0 pending. Test closed.")


if __name__ == "__main__":
    check()

"""Regression checks for the documentary controls. No vendor files required."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from spxv2.plan_check import ROOT, verify

with TemporaryDirectory() as tmp:
    base = Path(tmp)
    for folder in ("config", "notebooks", "docs"):
        shutil.copytree(ROOT / folder, base / folder, ignore=shutil.ignore_patterns("*.pdf"))
    shutil.copy(ROOT / "PROJECT_CHECKLIST.md", base)
    verify(base)
    for path, needle in [
        ("docs/ACCEPTANCE.md", "| C01 |"),
        ("PROJECT_CHECKLIST.md", "**N05**"),
        ("docs/CONTROLS.md", "BR28 →"),
        ("notebooks/ANN01_pinn.ipynb", "A13 •"),
        ("config/phases.json", "15_market"),
    ]:
        p = base / path
        original = p.read_text()
        assert needle in original, path
        p.write_text(original.replace(needle, "MISSING", 1))
        try:
            verify(base)
        except ValueError:
            print("Rejected:", path)
        else:
            raise AssertionError(path)
        finally:
            p.write_text(original)

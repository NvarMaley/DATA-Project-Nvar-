"""Execute English preparation notebooks with a new process for each stage.

OpenAI Codex was asked to build the preparation-only replay and isolation checks.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from hashlib import sha256
import argparse
import json
import os
import sys

import nbformat
from nbclient import NotebookClient
from spxv2.plan_check import verify
from spxv2.stage import ROOT, digest


@contextmanager
def local_kernel():
    """Use the exact interpreter that starts this runner, independent of user kernels."""
    previous = os.environ.get("JUPYTER_PATH")
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "kernels" / "spx-preparation"
        target.mkdir(parents=True)
        definition = dict(display_name="SPX preparation", language="python",
                          argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"])
        (target / "kernel.json").write_text(json.dumps(definition))
        os.environ["JUPYTER_PATH"] = os.pathsep.join([tmp] + ([previous] if previous else []))
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = previous


def replay(stage):
    path = ROOT / "notebooks" / (stage + ".ipynb")
    original = digest(path)
    nb = nbformat.read(path, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    if nb.metadata.get("mode") != "preparation" or len(code) < 3:
        raise ValueError("Unexpected stage type")
    if any(c.outputs or c.execution_count is not None for c in code):
        raise ValueError("Keep sources clean. Use a separate directory for executed copies.")
    client = NotebookClient(nb, timeout=3600 if stage in ("02_quotes","04_settlement","03_forward","05_iv","06_heston","07_pde","08_mc","09_calibration") else 90, kernel_name="spx-preparation", allow_errors=False)
    client.execute(cwd=str(path.parent))
    if [c.execution_count for c in code] != list(range(1,len(code)+1)):
        raise RuntimeError(stage + ": unexpected execution order")
    if original != digest(path):
        raise RuntimeError(stage + ": source changed during replay")
    evidence = ''.join(o.get("text","") for o in code[-1].outputs).splitlines()
    receipt = next((ROOT / line for line in evidence if line.startswith("runs/preparation/")), None)
    if receipt is None or receipt.resolve().parent.parent != ROOT / "runs/preparation" / stage:
        raise ValueError((stage, evidence))
    if digest(receipt) != receipt.parent.name or json.loads(receipt.read_text())["scientific_result"] is not False:
        raise RuntimeError("Receipt validation failed")
    dest = receipt.parent / "executed.ipynb"
    nbformat.validate(nb)
    nbformat.write(nb, dest)
    print(stage, len(code), original[:12], str(dest.relative_to(ROOT))[:45], flush=True)
    return dict(stage=stage, source=original, executed=digest(dest), receipt=digest(receipt),
                cells=len(code), status="preparation only")


def main():
    parser = argparse.ArgumentParser(description="Replay contracts without opening market data")
    plan = json.loads((ROOT / "config/stages.json").read_text())
    parser.add_argument("stage", choices=["all", *plan])
    args = parser.parse_args()
    verify()
    stages = list(plan) if args.stage == "all" else [args.stage]
    with local_kernel():
        entries = [replay(step) for step in stages]
    if len(entries) != len(stages):
        raise ValueError("Incomplete replay")
    body = json.dumps(entries,indent=2)
    folder = ROOT / "runs/preparation"
    (folder / (args.stage + "-" + sha256(body.encode()).hexdigest()[:12] + ".json")).write_text(body)
    print(len(entries), "stages completed. No scientific run.")


if __name__ == "__main__":
    main()

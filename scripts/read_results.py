"""Build an offline reader without executing notebook code. OpenAI Codex assisted."""
from hashlib import sha256
from html import escape
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def read_checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed notebook: {path.name}")
    return json.loads(data)


def render(entry):
    name = entry["notebook"]
    clean = read_checked(ROOT / "notebooks" / name, entry["source_sha256"])
    saved = read_checked(ROOT / "executed" / name, entry["public_sha256"])
    if len(clean["cells"]) != len(saved["cells"]) or entry["scientific_result"] is not False:
        raise ValueError(name)
    number = 0
    blocks = []
    for original, cell in zip(clean["cells"], saved["cells"], strict=True):
        if original["cell_type"] != cell["cell_type"]:
            raise ValueError(name)
        source = escape("".join(cell["source"]))
        if cell["cell_type"] == "markdown":
            blocks.append(f"<pre>{source}</pre>")
            continue
        number += 1
        if original["source"] != cell["source"] or cell["execution_count"] != number:
            raise ValueError(name)
        blocks.append(f"<details><summary>Code {number}</summary><pre>{source}</pre></details>")
        for out in cell["outputs"]:
            if out["output_type"] == "stream" and out["name"] == "stdout":
                value = out["text"]
            elif out["output_type"] == "execute_result" and set(out["data"]) == {"text/plain"}:
                value = out["data"]["text/plain"]
            else:
                raise ValueError(f"Inspect output in {name}")
            blocks.append("<pre class=output>" + escape("".join(value)) + "</pre>")
    if number != entry["code_cells"]:
        raise ValueError(name)
    return "".join(blocks)


def main():
    stages = json.loads((ROOT / "config/stages.json").read_text())
    entries = json.loads((ROOT / "executed/index.json").read_text())
    if [e["notebook"] for e in entries] != [s + ".ipynb" for s in stages]:
        raise ValueError("Incomplete or reordered notebook list")
    page = ["""<!doctype html><meta charset=utf-8><title>SPX study | Saved outputs</title>
    <style>body{max-width:960px;margin:3% auto;padding:1em;font:17px/1.55 system-ui;color:#173348}
    pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.5 monospace}
    .output{background:#e6f5f1;padding:1em}summary,a{cursor:pointer;color:#075e71}
    section{border-top:2px solid #abc;margin-top:3em}</style>
    <h1 id="top">SPX study · Saved outputs</h1>
    <p>Preparation snapshots. Calendar counts and baseline calibration aggregates are available.
    Sensitivity checks remain open. Later worked examples do not establish market performance.
    Green panels show recorded outputs. Expand code to inspect each calculation.</p>"""]
    for stage in stages:
        page.append(f'<a href="#{stage}">{escape(stage)}</a> · ')
    for stage, entry in zip(stages, entries, strict=True):
        page.append(f'<section id="{stage}"><a href="#top">Contents</a><h2>{escape(stage)}</h2>')
        page.append(render(entry) + "</section>")
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/review09.py")], check=True)
    folder = ROOT / "runs/offline09"
    table = escape((folder / "validation09.md").read_text())
    page.insert(1, f"<h2>09 · Baseline calibration</h2><pre class=output>{table}</pre>")
    target = folder / "index.html"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        output.write("\n".join(page))
    Path(output.name).replace(target)
    print("Open runs/offline09/index.html")


if __name__ == "__main__":
    main()

"""Run all preparation cells independently. OpenAI Codex assisted with this check."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, str(root / "scripts/replay.py"), "all"], cwd=root, check=True)

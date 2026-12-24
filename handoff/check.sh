#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ -x .venv-pc/bin/python ]]; then
  export SPX_PYTHON="$PWD/.venv-pc/bin/python"
fi
./python.sh scripts/verify_evidence.py
./python.sh handoff/smoke.py
./python.sh scripts/replay.py 10_synthetic
echo 'PC preparation passed. No market inputs loaded. Full generation remains open.'

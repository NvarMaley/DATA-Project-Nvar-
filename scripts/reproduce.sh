#!/bin/sh
# OpenAI Codex assisted with replay automation.
set -eu
cd "$(dirname "$0")/.."
if [ -z "${SPX_PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then
    export SPX_PYTHON="$PWD/.venv/bin/python"
  else
    export SPX_PYTHON=python3
  fi
fi
./python.sh scripts/check_delivery.py
./python.sh scripts/replay_delivery.py

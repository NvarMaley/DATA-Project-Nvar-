#!/bin/sh
# OpenAI Codex assisted with the local preparation command.
set -eu
cd "$(dirname "$0")"
if [ -z "${SPX_PYTHON:-}" ]; then
    if [ -x .venv/bin/python ]; then
        export SPX_PYTHON="$PWD/.venv/bin/python"
    elif [ -f private/env-launch.sh ]; then
        . ./private/env-launch.sh
    fi
fi
./python.sh -m spxv2.plan_check
./python.sh scripts/capacity.py
./python.sh tests/test_quotes.py
./python.sh tests/test_examples.py
./python.sh tests/test_inventory.py
./python.sh tests/test_reference.py
./python.sh tests/test_ledger.py
./python.sh tests/test_comparison.py
./python.sh tests/test_contracts.py
./python.sh tests/test_plan.py
./python.sh scripts/replay.py "${1:-00_protocol}"

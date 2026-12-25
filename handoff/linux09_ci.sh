#!/usr/bin/env bash
# OpenAI Codex assisted. Uses only the public checkout and generated fixtures.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(uname -s)" = Linux
test "$(uname -m)" = x86_64
test ! -e runs/forward
test ! -e runs/calibration
bash -n handoff/cloud09.sh
bash -n handoff/cloud_worker.sh
bash handoff/cloud09.sh plan
bash handoff/setup.sh
source .venv-pc/bin/activate
./python.sh -m unittest discover -s handoff -p 'test*.py'
./python.sh -m unittest discover -s tests -p 'test_calibration09.py'
test ! -e runs/forward
test ! -e runs/calibration

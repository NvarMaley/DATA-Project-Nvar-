#!/usr/bin/env bash
# OpenAI Codex assisted. Run in the Linux filesystem of WSL2 or on macOS.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$PWD" == /mnt/* ]]; then
  echo 'Clone in your Linux home directory first.' >&2
  exit 1
fi
umask 077
py="${PYTHON312:-python3.12}"
"$py" -c 'import sys; assert sys.version_info[:2]==(3,12), "Use Python 3.12"'
export CXX="${CXX:-clang++}"
command -v "$CXX" >/dev/null
if [[ ! -e .venv-pc ]]; then
  "$py" -m venv .venv-pc
fi
source .venv-pc/bin/activate
python -c 'import sys; assert sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix'
python -m pip install --disable-pip-version-check -r requirements-preparation.txt -r handoff/requirements.txt
python -m pip check
python -m ipykernel install --sys-prefix --name spx-pc --display-name 'SPX project (Python 3.12)'
bash handoff/check.sh

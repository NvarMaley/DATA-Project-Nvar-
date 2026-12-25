#!/usr/bin/env bash
# OpenAI Codex assisted. One bounded batch, detached from the SSH terminal.
set -eu
umask 077
cd "$(dirname "$0")/.."
source .venv-pc/bin/activate
export CXX=clang++ MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
mode="$1"
month="$2"
workers="$3"
[[ "$mode" == run || "$mode" == pilot ]]
[[ "$month" =~ ^(201[0-9]|202[0-2])(0[1-9]|1[0-2])$ ]]
[[ "$workers" =~ ^[1-8]$ ]]
exec >>"$HOME/.spx09/$month.log" 2>&1
trap 'printf "Exit %s at %s\n" "$?" "$(date -u)"' EXIT
echo "$mode $month $workers $(date -u)"
if [[ "$mode" == pilot ]]; then
  timeout 90m ./python.sh handoff/cloud09.py pilot "$month" --workers 2
  touch "$HOME/.spx09/pilot-$month.ok"
else
  test -f "$HOME/.spx09/pilot-$month.ok"
  timeout 6h ./python.sh handoff/cloud09.py run "$month" --workers "$workers"
fi

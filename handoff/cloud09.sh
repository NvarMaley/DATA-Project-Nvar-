#!/usr/bin/env bash
# OpenAI Codex assisted. Control a dedicated remote account from the live Mac.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
server=spx09
month="${2:-202212}"
count="${3:-4}"
action="${1:-plan}"
here="$PWD/private/cloud09"
sshflags=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ConnectTimeout=15)
sshcmd() { ssh "${sshflags[@]}" "$server" "$@"; }
local09() { ./python.sh handoff/cloud09.py "$@"; }
error() { echo "$*" >&2; exit 1; }
[[ "$month" =~ ^(201[0-9]|202[0-2])(0[1-9]|1[0-2])$ && "$month" != 201001 ]] || error 'Select a non-pilot pretest month'
[[ "$count" =~ ^[1-8]$ ]] || error 'Choose 1 to 8 workers'
if [[ "$action" == plan ]]; then
  echo 'No connection. Order: init, control, approve, send YYYYMM, pilot YYYYMM, status, run YYYYMM 4, get YYYYMM, merge YYYYMM.'
  echo 'Reserve the SSH alias spx09. Use the dedicated non-root Ubuntu 24.04 x86_64 account.'
  exit 0
fi
if [[ "$action" == merge ]]; then
  local09 merge "$month"
  exit 0
fi
revision=$(git rev-parse HEAD)
git diff --quiet HEAD -- || error 'Review tracked changes first'
remote='cd "$HOME/spx09-study" && source .venv-pc/bin/activate && export CXX=clang++ MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1'
same() {
  [[ "$(sshcmd 'cd ~/spx09-study && git rev-parse HEAD && git diff --quiet HEAD --')" == "$revision" ]] ||
    error 'Use the same clean checkout on both machines'
}
upload() {
  local path="$1"
  [[ -d "$here/$path" ]] || error 'Missing private job'
  sshcmd "umask 077; mkdir -p ~/.spx09/$path"
  scp -qr "${sshflags[@]}" "$here/$path/." "$server:.spx09/$path/"
}
download() {
  local path="$1"
  local dest
  dest=$(mktemp -d "$here/.fetch.XXXXXXXX")
  scp -qr "${sshflags[@]}" "$server:.spx09/$path" "$dest/"
  if [[ -d "$here/$path" ]]; then
    diff -qr "$here/$path" "$dest/$path" || error 'Different local results; inspect both private copies'
  else
    mv "$dest/$path" "$here/$path"
  fi
}
case "$action" in
  init)
    url=$(git remote get-url origin)
    [[ "$url" =~ ^https://github\.com/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.git$ ]] || error 'Use the public HTTPS origin'
    [[ "$(git ls-remote origin refs/heads/main | awk '{print $1}')" == "$revision" ]] || error 'Mac and GitHub must agree'
    sshcmd 'set -eu; test "$(id -u)" -ne 0; test "$(uname -m)" = x86_64; . /etc/os-release; test "$ID" = ubuntu; test "$VERSION_ID" = 24.04; command -v tmux; test "$(nproc)" -ge 2; test "$(df -Pk "$HOME" | tail -1 | awk "{print \$4}")" -gt 6000000'
    sshcmd "set -eu; umask 077; mkdir -p ~/.spx09; if [ ! -e ~/spx09-study ]; then git -c core.autocrlf=false clone --single-branch --depth 1 -b main $url ~/spx09-study; fi"
    same
    sshcmd 'cd ~/spx09-study && bash handoff/setup.sh && source .venv-pc/bin/activate && ./python.sh -m unittest discover -s handoff -p "test_cloud09.py"'
    ;;
  control)
    same
    [[ -d "$here/common" ]] || local09 reference
    local09 stage-check
    upload common
    sshcmd "$remote && ./python.sh handoff/cloud09.py control"
    ;;
  approve)
    same
    mkdir -p "$here"
    download comparison
    local09 approve
    scp -q "${sshflags[@]}" "$here/approval.json" "$server:.spx09/approval.json"
    ;;
  send)
    same
    [[ -f "$here/approval.json" ]] || error 'First compare the common date'
    local09 stage "$month"
    upload "$month"
    ;;
  pilot|run)
    same
    sshcmd "tmux has-session -t spx09 2>/dev/null && exit 1 || exit 0" || error 'A server job may already be running'
    if [[ "$action" == run ]]; then
      sshcmd "test -f ~/.spx09/pilot-$month.ok" || error 'Finish the two-engine monthly pilot first'
    fi
    sshcmd "cd ~/spx09-study && tmux new-session -d -s spx09 bash handoff/cloud_worker.sh $action $month $count"
    echo "Requested $action for $month. Check the log with: bash handoff/cloud09.sh status $month"
    ;;
  status)
    sshcmd "date -u; uptime; free -h; df -h ~; tmux ls || true; tail -n 12 ~/.spx09/$month.log"
    ;;
  get)
    same
    download "return-$month"
    local09 check "$month"
    ;;
  *) error 'Run bash handoff/cloud09.sh plan for supported actions' ;;
esac

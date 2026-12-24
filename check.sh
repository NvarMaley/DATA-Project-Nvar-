#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -z "${SPX_PYTHON:-}" ]; then
    for candidate in .venv/bin/python; do
        if [ -x "$candidate" ]; then
            export SPX_PYTHON="$candidate"
            break
        fi
    done
fi
./python.sh -m pip check
./python.sh -m spxv2.setup_check

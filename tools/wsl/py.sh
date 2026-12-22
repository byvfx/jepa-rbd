#!/usr/bin/env bash
# Run a repo script inside the env: tools/wsl/py.sh experiments/foo.py --args
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
cd "$REPO"
exec "$PY" "$@"

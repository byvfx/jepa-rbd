#!/usr/bin/env bash
# One-time: install RODEO and this repo editable into RODEO's env, so `import rodeo` and `import jepa_rbd` work
# from any folder. Re-run after moving either checkout.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
[ -d "$RODEO_REPO/rodeo" ] || { echo "RODEO checkout not found at '$RODEO_REPO'; set RODEO_REPO" >&2; exit 1; }
"$PY" -m pip install --no-deps -e "$RODEO_REPO"
"$PY" -m pip install --no-deps -e "$REPO"
"$PY" -c "import rodeo, jepa_rbd, torch; print('rodeo', rodeo.__file__); print('jepa_rbd', jepa_rbd.__file__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

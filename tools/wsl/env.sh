# Source me inside WSL: puts RODEO's conda env (python + gcc for Triton) first on PATH.
# RODEO_REPO defaults to the rodeo checkout next to this one; override it if yours lives elsewhere.
export NEDO_ENV="${NEDO_ENV:-$HOME/envs/nedo}"
export PATH="$NEDO_ENV/bin:$PATH"
export CC="$NEDO_ENV/bin/gcc"
export CXX="$NEDO_ENV/bin/g++"
export PY="$NEDO_ENV/bin/python"
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export RODEO_REPO="${RODEO_REPO:-$(cd "$REPO/../rodeo" 2>/dev/null && pwd)}"

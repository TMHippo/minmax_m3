#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
PYTHON="$MM3_ROOT/venv/bin/python"
[[ -x "$PYTHON" ]] || { echo 'Run setup_vast.sh first.' >&2; exit 1; }
mkdir -p "$MM3_ROOT/locks" "$MM3_ROOT/logs"
exec 8>"$MM3_ROOT/locks/server.lock"
flock -n 8 || { echo 'The managed ComfyUI server is already running.' >&2; exit 1; }
exec "$PYTHON" -m m3_pipeline serve --root "$MM3_ROOT" --port "$MM3_PORT" --profile "$MM3_PROFILE"

#!/usr/bin/env bash
# Manage the ComfyUI service inside a RunPod pod through the RunPod CLI.
set -euo pipefail
umask 077

SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SOURCE_DIR/scripts/providers.sh"
if [[ -f "$SOURCE_DIR/.mm3-runpod.env" ]]; then
  # Environment overrides beat saved settings.
  _saved_pod="${MM3_RUNPOD_POD_ID-}"
  _saved_root="${MM3_REMOTE_ROOT-}"
  source "$SOURCE_DIR/.mm3-runpod.env"
  MM3_RUNPOD_POD_ID="${_saved_pod:-${MM3_RUNPOD_POD_ID-}}"
  MM3_REMOTE_ROOT="${_saved_root:-${MM3_REMOTE_ROOT-}}"
  unset _saved_pod _saved_root
fi
POD_ID="${MM3_RUNPOD_POD_ID:?No pod id; run scripts/setup_runpod.sh first.}"
ACTION="${1:-status}"
case "$ACTION" in
  start|stop|restart|status|logs) ;;
  *) echo 'Usage: bash scripts/runpod.sh {start|stop|restart|status|logs}' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Expected one action.' >&2; exit 2; }
command -v runpod >/dev/null || { echo 'Install the RunPod CLI first.' >&2; exit 1; }

REMOTE_SCRIPT=$(cat <<REMOTE
set -euo pipefail
cd "$(printf '%q' "$MM3_REMOTE_ROOT")"
case "$ACTION" in
  logs) tail -n 60 "$(printf '%q' "${MM3_REMOTE_ROOT}/logs/comfy.log")" ;;
  *) bash scripts/vast.sh "$ACTION" ;;
esac
REMOTE
)
runpod pod ssh "$POD_ID" -- bash -lc "$REMOTE_SCRIPT"

#!/usr/bin/env bash
# Manage the ComfyUI service inside a Google Colab runtime via google-colab-cli.
set -euo pipefail
umask 077

SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SOURCE_DIR/scripts/providers.sh"
if [[ -f "$SOURCE_DIR/.mm3-colab.env" ]]; then
  _saved_session="${MM3_COLAB_SESSION-}"
  _saved_root="${MM3_REMOTE_ROOT-}"
  source "$SOURCE_DIR/.mm3-colab.env"
  MM3_COLAB_SESSION="${_saved_session:-${MM3_COLAB_SESSION-}}"
  MM3_REMOTE_ROOT="${_saved_root:-${MM3_REMOTE_ROOT-}}"
  unset _saved_session _saved_root
fi
SESSION="${MM3_COLAB_SESSION:?No session; run scripts/setup_colab.sh first.}"
ACTION="${1:-status}"
case "$ACTION" in
  start|stop|restart|status|logs|release) ;;
  *) echo 'Usage: bash scripts/colab.sh {start|stop|restart|status|logs|release}' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Expected one action.' >&2; exit 2; }
command -v colab >/dev/null || { echo 'Install google-colab-cli first.' >&2; exit 1; }

if [[ "$ACTION" == "release" ]]; then
  colab stop -s "$SESSION"
  echo "Colab session '$SESSION' released."
  exit 0
fi

REMOTE_SCRIPT=$(cat <<REMOTE
set -euo pipefail
cd "$(printf '%q' "$MM3_REMOTE_ROOT")"
case "$ACTION" in
  logs) tail -n 60 "$(printf '%q' "${MM3_REMOTE_ROOT}/logs/comfy.log")" ;;
  *) bash scripts/vast.sh "$ACTION" ;;
esac
REMOTE
)
colab ssh -s "$SESSION" -- bash -lc "$REMOTE_SCRIPT"
if [[ "$ACTION" == "stop" && "${MM3_COLAB_RELEASE_ON_STOP:-0}" == "1" ]]; then
  colab stop -s "$SESSION"
  echo "Colab session '$SESSION' released."
fi

#!/usr/bin/env bash
# Manage the detached MiniMax-M3 serving session; it survives an SSH disconnect.
set -euo pipefail
umask 077

SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$SOURCE_DIR/.mm3-cluster.env" ]]; then
  _saved_engine="${MM3_CLUSTER_ENGINE-}"
  _saved_profile="${MM3_CLUSTER_PROFILE-}"
  _saved_port="${MM3_CLUSTER_PORT-}"
  _saved_tp="${MM3_CLUSTER_TP-}"
  _saved_dir="${MM3_CLUSTER_MODEL_DIR-}"
  source "$SOURCE_DIR/.mm3-cluster.env"
  MM3_CLUSTER_ENGINE="${_saved_engine:-${MM3_CLUSTER_ENGINE-}}"
  MM3_CLUSTER_PROFILE="${_saved_profile:-${MM3_CLUSTER_PROFILE-}}"
  MM3_CLUSTER_PORT="${_saved_port:-${MM3_CLUSTER_PORT-}}"
  MM3_CLUSTER_TP="${_saved_tp:-${MM3_CLUSTER_TP-}}"
  MM3_CLUSTER_MODEL_DIR="${_saved_dir:-${MM3_CLUSTER_MODEL_DIR-}}"
  unset _saved_engine _saved_profile _saved_port _saved_tp _saved_dir
fi
ACTION="${1:-status}"
WAIT_SECONDS="${MM3_START_TIMEOUT:-300}"
[[ "$WAIT_SECONDS" =~ ^[1-9][0-9]*$ ]] || { echo 'MM3_START_TIMEOUT must be a positive number of seconds.' >&2; exit 2; }
case "$ACTION" in
  start|stop|restart|status|logs) ;;
  *) echo 'Usage: bash scripts/vast_m3.sh {start|stop|restart|status|logs}' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Expected one action.' >&2; exit 2; }
: "${MM3_ROOT:?Run scripts/setup_m3_cluster.sh first.}"
: "${MM3_CLUSTER_ENGINE:?Run scripts/setup_m3_cluster.sh first.}"
command -v tmux >/dev/null || { echo 'tmux is missing; run setup first.' >&2; exit 1; }
command -v flock >/dev/null || { echo 'flock is missing; run setup first.' >&2; exit 1; }
mkdir -p "$MM3_ROOT/logs" "$MM3_ROOT/locks"
SOCKET="mm3-m3-$(printf '%s' "$MM3_ROOT" | cksum | cut -d ' ' -f 1)"
LOG="$MM3_ROOT/logs/m3-serve.log"
URL="http://127.0.0.1:${MM3_CLUSTER_PORT:-8000}"
running() { tmux -L "$SOCKET" has-session -t '=m3' 2>/dev/null; }
ready() { curl --fail --silent --max-time 3 --output /dev/null "$URL/v1/models"; }

if [[ "$ACTION" == logs ]]; then
  touch "$LOG"
  exec tail -n 60 -f "$LOG"
fi
if [[ "$ACTION" == status ]]; then
  if running; then
    if ready; then echo "M3 engine ready: $URL/v1/models"; else echo "M3 engine starting or unhealthy; see $LOG"; exit 1; fi
  else
    echo "M3 serving is stopped. Log: $LOG"
    exit 1
  fi
  exit 0
fi

exec 7>"$MM3_ROOT/locks/service.lock"
flock -n 7 || { echo 'Another cluster service command is running.' >&2; exit 1; }
if [[ "$ACTION" == stop || "$ACTION" == restart ]]; then
  if running; then
    tmux -L "$SOCKET" kill-session -t '=m3'
    # Allow the engine process to release the serving port before restarting.
    for ((attempt=0; attempt<30; attempt++)); do
      if ! (exec 3<>"/dev/tcp/127.0.0.1/${MM3_CLUSTER_PORT:-8000}") 2>/dev/null; then break; fi
      sleep 1
    done
    echo 'M3 engine stopped.'
  else
    echo 'M3 serving is already stopped.'
  fi
  [[ "$ACTION" == restart ]] || exit 0
fi
if running; then
  if ready; then echo "M3 engine already ready: $URL"; exit 0; fi
  echo 'M3 session already exists; checking startup.'
else
  [[ -x "$MM3_ROOT/venv/bin/python" ]] || { echo 'Run scripts/setup_m3_cluster.sh first.' >&2; exit 1; }
  LAUNCHER="$MM3_ROOT/locks/start-m3.sh"
  {
    printf '#!/usr/bin/env bash\nset -euo pipefail\n'
    printf 'cd %q\n' "$SOURCE_DIR"
    printf 'exec %q -m m3_pipeline serve-m3 --engine %q --profile %q --port %q --tp-size %q --model-dir %q >> %q 2>&1\n' \
      "$MM3_ROOT/venv/bin/python" "$MM3_CLUSTER_ENGINE" "$MM3_CLUSTER_PROFILE" "${MM3_CLUSTER_PORT:-8000}" \
      "${MM3_CLUSTER_TP:-1}" "$MM3_CLUSTER_MODEL_DIR" "$LOG"
  } > "$LAUNCHER"
  tmux -L "$SOCKET" new-session -d -s m3 -c "$SOURCE_DIR" bash "$LAUNCHER" 7>&-
fi
echo "Waiting for the M3 engine; log: $LOG"
DEADLINE=$((SECONDS + WAIT_SECONDS))
while (( SECONDS < DEADLINE )); do
  if ! running; then
    echo "M3 engine exited during startup. Last log lines:" >&2
    tail -n 40 "$LOG" >&2 || true
    exit 1
  fi
  if ready; then
    echo "M3 engine ready: $URL/v1/models"
    exit 0
  fi
  sleep 2
done
echo "M3 engine is still starting or unhealthy after ${WAIT_SECONDS}s; session left running. See $LOG." >&2
exit 1

#!/usr/bin/env bash
# Shared by the Vast helpers. Explicit environment values override saved settings.
SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$SOURCE_DIR/.mm3-vast.env" ]]; then
  _mm3_root="${MM3_ROOT-}"
  _mm3_profile="${MM3_PROFILE-}"
  _mm3_port="${MM3_PORT-}"
  source "$SOURCE_DIR/.mm3-vast.env"
  MM3_ROOT="${_mm3_root:-${MM3_ROOT-}}"
  MM3_PROFILE="${_mm3_profile:-${MM3_PROFILE-}}"
  MM3_PORT="${_mm3_port:-${MM3_PORT-}}"
  unset _mm3_root _mm3_profile _mm3_port
fi
if [[ -z "${MM3_ROOT:-}" ]]; then
  if command -v mountpoint >/dev/null && mountpoint -q /data; then
    MM3_ROOT=/data/minimax-m3
  elif [[ -d /workspace ]]; then
    MM3_ROOT=/workspace/minimax-m3
  else
    MM3_ROOT="$SOURCE_DIR/.runtime"
  fi
fi
if [[ -d "$MM3_ROOT" ]]; then
  MM3_ROOT="$(cd -- "$MM3_ROOT" && pwd -P)"
fi
MM3_PROFILE="${MM3_PROFILE:-int8-encoder}"
MM3_PORT="${MM3_PORT:-8188}"
[[ "$MM3_PORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$MM3_PORT >= 1 && 10#$MM3_PORT <= 65535 )) || { echo 'MM3_PORT must be between 1 and 65535.' >&2; return 2; }
MM3_PORT=$((10#$MM3_PORT))
export MM3_ROOT MM3_PROFILE MM3_PORT

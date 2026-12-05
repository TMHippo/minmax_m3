#!/usr/bin/env bash
# Provider detection shared by the multi-provider deployment helpers.
# The in-instance install steps (setup.sh) stay provider-agnostic; wrappers
# only handle instance creation, teardown, and remote command execution.
SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MM3_PROVIDER="${MM3_PROVIDER:-vast}"
case "$MM3_PROVIDER" in
  vast|runpod|colab) ;;
  *) echo "MM3_PROVIDER must be vast, runpod, or colab." >&2; return 2 2>/dev/null || exit 2 ;;
esac
case "$MM3_PROVIDER" in
  runpod) MM3_REMOTE_ROOT="${MM3_REMOTE_ROOT:-/workspace/minimax-m3}" ;;
  colab) MM3_REMOTE_ROOT="${MM3_REMOTE_ROOT:-/content/minimax-m3}" ;;
  *) MM3_REMOTE_ROOT="${MM3_REMOTE_ROOT:-/data/minimax-m3}" ;;
esac
export MM3_PROVIDER MM3_REMOTE_ROOT

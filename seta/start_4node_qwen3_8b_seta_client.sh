#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible wrapper -> profiles/qwen3_8b_seta_{nothink,think}.env.
# Usage:
#   MODE=nothink bash start_4node_qwen3_8b_seta_client.sh [EXP_NAME]
#   MODE=think   bash start_4node_qwen3_8b_seta_client.sh [EXP_NAME]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${MODE:-}" ]; then
  case "${MODE}" in
    nothink) export PROFILE="qwen3_8b_seta_nothink" ;;
    think)   export PROFILE="qwen3_8b_seta_think" ;;
    *)
      echo "ERROR: Invalid MODE='${MODE}'. Expected 'nothink' or 'think'." >&2
      exit 1
      ;;
  esac
else
  export PROFILE="${PROFILE:-qwen3_8b_seta_nothink}"
fi
exec "${SCRIPT_DIR}/launch_seta_client.sh" "$@"

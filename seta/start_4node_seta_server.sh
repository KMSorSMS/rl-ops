#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible wrapper -> profiles/qwen38_27b_seta.env.
# Usage: bash start_4node_seta_server.sh [EXP_NAME]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROFILE="${PROFILE:-qwen38_27b_seta}"
exec "${SCRIPT_DIR}/launch_tinker_server.sh" "$@"

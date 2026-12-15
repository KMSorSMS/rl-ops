#!/usr/bin/env bash
set -euo pipefail

# Generic profile-driven Miles Full-FT Tinker Server launcher (4-node / 32xH20 or custom topology).
#
# Usage:
#   PROFILE=qwen3_8b_seta_nothink bash launch_tinker_server.sh [EXP_NAME]
#   PROFILE=qwen3_8b_seta_think   bash launch_tinker_server.sh [EXP_NAME]
#   PROFILE=qwen38_27b_seta       bash launch_tinker_server.sh [EXP_NAME]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"
# shellcheck source=../lib/ray_miles_server.sh
source "${SCRIPT_DIR}/../lib/ray_miles_server.sh"

rlops_init_common_defaults
PROFILE="${PROFILE:-qwen3_8b_seta_nothink}"
rlops_load_profile "${PROFILE}"

EXP_NAME="${1:-${DEFAULT_EXP_NAME}}"
rlops_launch_miles_tinker_server "${EXP_NAME}"

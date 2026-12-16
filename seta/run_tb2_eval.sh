#!/usr/bin/env bash
set -euo pipefail

# Declarative Terminal-Bench 2.0 (89 tasks) evaluator via vf-run + verifiers-agentenv + AgentENV.
# Runs on CPU workbench against any OpenAI-compatible SGLang server (Base Qwen3-8B or RL Step N).
#
# Usage:
#   # Dry-run config validation (does not require live SGLang or sap3 sandboxes)
#   DRY_RUN=1 bash run_tb2_eval.sh tb2-qwen3-8b-base
#
#   # Quick 2-task smoke test
#   LIMIT=2 bash run_tb2_eval.sh tb2-qwen3-8b-smoke
#
#   # Full 89-task Terminal-Bench 2.0 benchmark (pass@1 or avg@k via NUM_ROLLOUTS)
#   BASE_URL=http://127.0.0.1:8000/v1 bash run_tb2_eval.sh tb2-qwen3-8b-base
#   BASE_URL=http://127.0.0.1:8000/v1 bash run_tb2_eval.sh tb2-qwen3-8b-step000010

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

RUN_NAME="${1:-tb2-qwen3-8b-eval}"
rlops_init_common_defaults

TB2_CONFIG="${TB2_CONFIG:-${RL_ROOT}/seta-tasks/alidev1-tb2-qwen3-8b.toml}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-${RL_ROOT}/evals/terminal-bench-2}"
VF_RUN_BIN="${VF_RUN_BIN:-/opt/venvs/tinker/bin/vf-run}"

BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-8B}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-1}"
MAX_CONCURRENT="${MAX_CONCURRENT:-32}"
LIMIT="${LIMIT:-}"
DRY_RUN="${DRY_RUN:-0}"
TUNNEL_URL="${TUNNEL_URL:-http://${SAP3_TUNNEL_BIND_IP}:${SAP3_TUNNEL_REMOTE_PORT}}"
TUNNEL_PORT="${TUNNEL_PORT:-${SAP3_TUNNEL_LOCAL_PORT}}"

export EVAL_API_KEY="${EVAL_API_KEY:-dummy-local-sglang}"
rlops_load_e2b_api_key

if [ ! -x "${VF_RUN_BIN}" ]; then
  echo "ERROR: vf-run not executable at ${VF_RUN_BIN}" >&2
  exit 1
fi
if [ ! -x "${AENV_BIN}" ]; then
  echo "ERROR: aenv not executable at ${AENV_BIN}" >&2
  exit 1
fi
if [ ! -f "${TB2_CONFIG}" ]; then
  echo "ERROR: Terminal-Bench 2.0 config not found at ${TB2_CONFIG}. Run prepare_tb2_eval.py first." >&2
  exit 1
fi

mkdir -p "${EVAL_OUT_DIR}"

EXTRA_ARGS=(
  --run.name "${RUN_NAME}"
  --run.dir "${RUN_NAME}"
  --output-dir "${EVAL_OUT_DIR}"
  --model "${MODEL_NAME}"
  --client.base-url "${BASE_URL}"
  --num-rollouts "${NUM_ROLLOUTS}"
  --max-concurrent "${MAX_CONCURRENT}"
)

if grep -Eq '^[[:space:]]*\[env\.interception\.tunnel\]' "${TB2_CONFIG}"; then
  EXTRA_ARGS+=(
    --env.interception.tunnel.url "${TUNNEL_URL}"
    --env.interception.tunnel.port "${TUNNEL_PORT}"
  )
fi

if [ -n "${LIMIT}" ]; then
  EXTRA_ARGS+=(--select.limit "${LIMIT}")
fi

if [ "${DRY_RUN}" = "1" ]; then
  echo "=== Dry-Run Validating Terminal-Bench 2.0 vf-run Config ==="
  exec "${VF_RUN_BIN}" @ "${TB2_CONFIG}" "${EXTRA_ARGS[@]}" --dry-run True
fi

# 1. Ensure AgentENV tunnel + eval SGLang endpoint are reachable
rlops_ensure_sap3_tunnel "/tmp/sap3_eval_tunnel.log" 0
curl -sf -m 5 "${BASE_URL}/models" >/dev/null || { echo "ERROR: Eval SGLang endpoint ${BASE_URL}/models unreachable" >&2; exit 1; }

echo "=== Starting Terminal-Bench 2.0 Evaluation ==="
echo "  RUN_NAME       : ${RUN_NAME}"
echo "  TB2_CONFIG     : ${TB2_CONFIG}"
echo "  BASE_URL       : ${BASE_URL} (model=${MODEL_NAME})"
echo "  ROLLOUTS/CONC  : r=${NUM_ROLLOUTS}, max_concurrent=${MAX_CONCURRENT}, limit=${LIMIT:-all(89)}"
echo "  OUTPUT_DIR     : ${EVAL_OUT_DIR}/${RUN_NAME}"

set +e
"${VF_RUN_BIN}" @ "${TB2_CONFIG}" "${EXTRA_ARGS[@]}"
RC=$?
set -e

TRACES_FILE="${EVAL_OUT_DIR}/${RUN_NAME}/traces.jsonl"
if [ -f "${TRACES_FILE}" ]; then
  "${PY_TINKER_BIN}" "${SCRIPT_DIR}/summarize_tb2_eval.py" "${TRACES_FILE}"
fi

exit "${RC}"

#!/usr/bin/env bash
set -euo pipefail

# Generic profile-driven SETA-Env RL Client launcher (runs on CPU pod co-located with Miles gateway).
#
# Supports both orthogonal advantage flags (ADV_BASELINE / ADV_STD_NORM) and legacy ADV_NORM overrides:
#   PROFILE=qwen3_8b_seta_nothink bash launch_seta_client.sh [EXP_NAME]
#   PROFILE=qwen3_8b_seta_think   bash launch_seta_client.sh [EXP_NAME]
#   PROFILE=qwen38_27b_seta       bash launch_seta_client.sh [EXP_NAME]
#   ADV_BASELINE=group_mean ADV_STD_NORM=batch PROFILE=qwen3_8b_seta_nothink bash launch_seta_client.sh my-dapo-exp

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

# Capture caller-provided advantage flags before loading profile defaults
_USER_SET_ADV_NORM="${ADV_NORM:+1}"
_USER_SET_ADV_ORTHO="${ADV_BASELINE:+1}${ADV_STD_NORM:+1}"

rlops_init_common_defaults
PROFILE="${PROFILE:-qwen3_8b_seta_nothink}"
rlops_load_profile "${PROFILE}"

EXP_NAME="${1:-${DEFAULT_EXP_NAME}}"
VF_CONFIG="${VF_CONFIG:-${RL_ROOT}/seta-tasks/${VF_CONFIG_NAME}}"

export TINKER_BASE_URL="${TINKER_BASE_URL:-http://127.0.0.1:${PORT:-26917}}"
export TINKER_API_KEY="${TINKER_API_KEY:-tml-alidev1-seta-full}"
rlops_load_e2b_api_key

RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
mkdir -p "${RUN_DIR}/logs"

# Resolve advantage CLI args without letting profile defaults shadow an explicit legacy ADV_NORM override
ADV_CLI_ARGS=()
if [ -n "${_USER_SET_ADV_ORTHO}" ]; then
  [ -n "${ADV_BASELINE:-}" ] && ADV_CLI_ARGS+=(adv_baseline="${ADV_BASELINE}")
  [ -n "${ADV_STD_NORM:-}" ] && ADV_CLI_ARGS+=(adv_std_norm="${ADV_STD_NORM}")
  ADV_DISPLAY="baseline=${ADV_BASELINE:-group_mean}, std_norm=${ADV_STD_NORM:-none}"
elif [ -n "${_USER_SET_ADV_NORM}" ]; then
  ADV_CLI_ARGS+=(adv_norm="${ADV_NORM}")
  ADV_DISPLAY="adv_norm=${ADV_NORM}"
else
  if [ -n "${PROFILE_ADV_BASELINE:-}" ]; then
    ADV_CLI_ARGS+=(adv_baseline="${PROFILE_ADV_BASELINE}")
  fi
  if [ -n "${PROFILE_ADV_STD_NORM:-}" ]; then
    ADV_CLI_ARGS+=(adv_std_norm="${PROFILE_ADV_STD_NORM}")
  fi
  ADV_CLI_ARGS+=(adv_norm="${PROFILE_ADV_NORM:-none}")
  ADV_DISPLAY="baseline=${PROFILE_ADV_BASELINE:-group_mean}, std_norm=${PROFILE_ADV_STD_NORM:-none}"
fi

RENDERER_EXTRA_ARGS=()
if [ -n "${RENDERER_THINKING_RETENTION:-}" ]; then
  RENDERER_EXTRA_ARGS+=(renderer_thinking_retention="${RENDERER_THINKING_RETENTION}")
fi
if [ -n "${CHAT_TEMPLATE_KWARGS:-}" ]; then
  RENDERER_EXTRA_ARGS+=(chat_template_kwargs="${CHAT_TEMPLATE_KWARGS}")
fi

LOSS_EXTRA_ARGS=()
if [ -n "${LOSS_FN_CONFIG:-}" ]; then
  LOSS_EXTRA_ARGS+=(loss_fn_config="${LOSS_FN_CONFIG}")
fi
if [ -n "${MIS_TOKEN_HIGH:-}" ]; then
  LOSS_EXTRA_ARGS+=(mis_token_high="${MIS_TOKEN_HIGH}")
fi

ASYNC_EXTRA_ARGS=()
if [ -n "${ASYNC_MAX_STEPS_OFF_POLICY:-}" ]; then
  ASYNC_EXTRA_ARGS+=(async_max_steps_off_policy="${ASYNC_MAX_STEPS_OFF_POLICY}")
  ASYNC_MODE_DISPLAY="async(staleness<=${ASYNC_MAX_STEPS_OFF_POLICY}, inflight=${ASYNC_MAX_INFLIGHT_GROUPS:-${GROUPS_PER_BATCH}})"
  if [ -n "${ASYNC_MAX_INFLIGHT_GROUPS:-}" ]; then
    ASYNC_EXTRA_ARGS+=(async_max_inflight_groups="${ASYNC_MAX_INFLIGHT_GROUPS}")
  fi
else
  ASYNC_MODE_DISPLAY="sync(dynamic_refill=${DYNAMIC_SAMPLING_REFILL}, pool=${DYNAMIC_SAMPLING_MAX_INFLIGHT_GROUPS}, max=${DYNAMIC_SAMPLING_MAX_GROUPS_MULTIPLIER}x)"
fi

# 1. Preflight checks
if [ ! -x "${AENV_BIN}" ]; then
  echo "ERROR: AgentENV CLI not executable at ${AENV_BIN}" >&2
  exit 1
fi
if [ ! -f "${VF_CONFIG}" ]; then
  echo "ERROR: Audited SETA config not found at ${VF_CONFIG}. Run prepare_seta_env.py first." >&2
  exit 1
fi

# 2. Ensure AgentENV tunnel + verify Miles Full-FT server matches target model
rlops_ensure_sap3_tunnel "/tmp/sap3_tunnel.log" 1
rlops_verify_tinker_server "${TINKER_BASE_URL}" "full_ft" "${BASE_MODEL}"

echo "=== Starting Full-FT SETA-Env RL Client (${BASE_MODEL}) ==="
echo "  PROFILE    : ${RLOPS_PROFILE_PATH}"
echo "  EXP_NAME   : ${EXP_NAME}"
echo "  TEMPLATE   : renderer=${RENDERER_NAME} (thinking_retention=${RENDERER_THINKING_RETENTION:-default}), chat_template_kwargs=${CHAT_TEMPLATE_KWARGS:-none}, max_tokens=${MAX_TOKENS}"
echo "  VF_CONFIG  : ${VF_CONFIG}"
echo "  AENV_BIN   : ${AENV_BIN} ($(${AENV_BIN} --version 2>/dev/null || echo unknown))"
echo "  OPTIM      : LR=${LR} (warmup=${LR_WARMUP_STEPS} steps), WD=${WEIGHT_DECAY}, beta1=${ADAM_BETA1}, beta2=${ADAM_BETA2}, eps=${ADAM_EPS}, grad_clip=${GRAD_CLIP_NORM}"
echo "  PPO/IS     : loss_fn=${LOSS_FN}, loss_fn_config=${LOSS_FN_CONFIG:-none}, mis_token_high=${MIS_TOKEN_HIGH:-none}, KL=${KL_PENALTY_COEF}, LORA_RANK=0 (Full-FT)"
echo "  GUARDRAILS : mode=${ASYNC_MODE_DISPLAY}, filter_uniform=${REMOVE_CONSTANT_REWARD_GROUPS}, max_rewinds=${DYNAMIC_SAMPLING_MAX_STRAGGLER_REWINDS}, max_infra_rewinds=${DYNAMIC_SAMPLING_MAX_INFRA_REWINDS:-2}, drop_failed=${DROP_FAILED_TRAJECTORIES}, turn_discount=${TURN_DISCOUNT}, ${ADV_DISPLAY}, token_mean_loss=${NORMALIZE_LOSS_BY_ACTIVE_TOKENS}"
echo "  BATCH      : ${GROUPS_PER_BATCH} groups x ${GROUP_SIZE} = $((GROUPS_PER_BATCH * GROUP_SIZE)) episodes/step (max_concurrent=${MAX_CONCURRENT_ROLLOUTS})"
echo "  CKPT       : save_every=${SAVE_EVERY}, rolling_save_every=${ROLLING_SAVE_EVERY:-0}, rolling_ttl_seconds=${ROLLING_TTL_SECONDS:-86400}"
echo "  RUN_DIR    : ${RUN_DIR}"

cd "${RL_ROOT}/tinker-cookbook"

exec "${PY_TINKER_BIN}" -u -m tinker_cookbook.recipes.verifiers_rl.train \
  model_name="${BASE_MODEL}" \
  tokenizer_path="${MODEL_PATH}" \
  renderer_name="${RENDERER_NAME}" \
  "${RENDERER_EXTRA_ARGS[@]}" \
  temperature="${TEMPERATURE:-1.0}" \
  max_tokens="${MAX_TOKENS}" \
  vf_env_id=verifiers-agentenv \
  vf_env_args="@${VF_CONFIG}" \
  dataset_n=-1 \
  dataset_seed="${SEED}" \
  num_epochs="${NUM_EPOCHS}" \
  groups_per_batch="${GROUPS_PER_BATCH}" \
  group_size="${GROUP_SIZE}" \
  max_concurrent_rollouts="${MAX_CONCURRENT_ROLLOUTS}" \
  lora_rank=0 \
  loss_fn="${LOSS_FN}" \
  "${LOSS_EXTRA_ARGS[@]}" \
  "${ASYNC_EXTRA_ARGS[@]}" \
  kl_penalty_coef="${KL_PENALTY_COEF}" \
  remove_constant_reward_groups="${REMOVE_CONSTANT_REWARD_GROUPS}" \
  dynamic_sampling_refill="${DYNAMIC_SAMPLING_REFILL}" \
  dynamic_sampling_max_groups_multiplier="${DYNAMIC_SAMPLING_MAX_GROUPS_MULTIPLIER}" \
  dynamic_sampling_max_inflight_groups="${DYNAMIC_SAMPLING_MAX_INFLIGHT_GROUPS}" \
  dynamic_sampling_max_straggler_rewinds="${DYNAMIC_SAMPLING_MAX_STRAGGLER_REWINDS}" \
  dynamic_sampling_max_infra_rewinds="${DYNAMIC_SAMPLING_MAX_INFRA_REWINDS:-2}" \
  drop_failed_trajectories="${DROP_FAILED_TRAJECTORIES}" \
  turn_discount="${TURN_DISCOUNT}" \
  "${ADV_CLI_ARGS[@]}" \
  normalize_loss_by_active_tokens="${NORMALIZE_LOSS_BY_ACTIVE_TOKENS}" \
  grad_clip_norm="${GRAD_CLIP_NORM}" \
  learning_rate="${LR}" \
  lr_warmup_steps="${LR_WARMUP_STEPS}" \
  weight_decay="${WEIGHT_DECAY}" \
  adam_beta1="${ADAM_BETA1}" \
  adam_beta2="${ADAM_BETA2}" \
  adam_eps="${ADAM_EPS}" \
  max_steps="${MAX_STEPS}" \
  eval_every=0 \
  save_every="${SAVE_EVERY}" \
  rolling_save_every="${ROLLING_SAVE_EVERY:-0}" \
  rolling_ttl_seconds="${ROLLING_TTL_SECONDS:-86400}" \
  seed="${SEED}" \
  deterministic="${DETERMINISTIC}" \
  save_run_fingerprint=True \
  behavior_if_log_dir_exists="${BEHAVIOR_IF_LOG_DIR_EXISTS}" \
  log_path="${RUN_DIR}"

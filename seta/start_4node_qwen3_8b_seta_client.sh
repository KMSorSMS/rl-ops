#!/usr/bin/env bash
set -euo pipefail

# Official-aligned Qwen3-8B Full-FT SETA-Env RL Client (runs on yzwliam-rl-cpu).
#
# Supports TWO audited reproduction recipes selectable via MODE:
#   - MODE=nothink (default — Route 1: Strict CAMEL-AI SETA Paper Table 9 / AReaL non-thinking):
#       renderer=qwen3_disable_thinking, enable_thinking=false,
#       max_tokens=10240 (matching official workflow.py:105 gconfig.max_new_tokens override),
#       VF_CONFIG=28k/30t (28672 ctx, 30 turns, VF_SUMMARIZE_THRESHOLD=0 -> no proactive summary),
#       LR=1.7e-5 (warmup=5 steps matching official run_train.sh -> config_train_remote_seta_v2.yaml
#       warmup_steps_proportion=0.001 over 10 epochs x 570 steps/epoch),
#       WD=0.017, beta1=0.9, beta2=0.999, eps=1e-8, grad_clip=1.0,
#       clip=[0.6, 1.4], mis_token_high=5.0, kl=0.0,
#       remove_constant_reward_groups=True, dynamic_sampling_refill=True (pool=6, 8 mixed/step),
#       drop_failed_trajectories=True, turn_discount=0.9, adv_norm=batch (raw reward -> discount -> batch z-score),
#       normalize_loss_by_active_tokens=True.
#   - MODE=think (Route 2: Miles + Terminus-2 thinking recipe):
#       renderer=qwen3, enable_thinking=true, max_tokens=16384,
#       VF_CONFIG=36k/32t (36864 ctx, 32 turns), LR=2e-6 (3-step warmup), WD=0.017,
#       clip=[0.8, 1.28], mis_token_high=5.0, kl=0.0, plus all C1/C2/C3 guardrails above.
#
# Usage (on yzwliam-rl-cpu co-located with Ray head node):
#   MODE=nothink bash start_4node_qwen3_8b_seta_client.sh [EXP_NAME]
#   MODE=think   bash start_4node_qwen3_8b_seta_client.sh [EXP_NAME]

MODE="${MODE:-nothink}"
case "${MODE}" in
  nothink)
    DEFAULT_EXP_NAME="exp-qwen3-8b-fullft-seta-nothink-01"
    DEFAULT_VF_CONFIG_NAME="alidev1-qwen3-8b-seta-full-28k-30t.json"
    DEFAULT_RENDERER="qwen3_disable_thinking"
    DEFAULT_CHAT_KWARGS='{"enable_thinking":false}'
    DEFAULT_MAX_TOKENS="10240"
    DEFAULT_LR="1.7e-5"
    # Official run_train.sh -> config_train_remote_seta_v2.yaml: 10 epochs x 570 steps x 0.001 = 5 steps
    DEFAULT_LR_WARMUP_STEPS="5"
    DEFAULT_LOSS_FN_CONFIG='{"clip_low_threshold":0.6,"clip_high_threshold":1.4}'
    ;;
  think)
    DEFAULT_EXP_NAME="exp-qwen3-8b-fullft-seta-think-01"
    DEFAULT_VF_CONFIG_NAME="alidev1-qwen3-8b-seta-full-36k-32t.json"
    DEFAULT_RENDERER="qwen3"
    DEFAULT_CHAT_KWARGS='{"enable_thinking":true}'
    DEFAULT_MAX_TOKENS="16384"
    DEFAULT_LR="2e-6"
    DEFAULT_LR_WARMUP_STEPS="3"
    DEFAULT_LOSS_FN_CONFIG='{"clip_low_threshold":0.8,"clip_high_threshold":1.28}'
    ;;
  *)
    echo "ERROR: Invalid MODE='${MODE}'. Expected 'nothink' or 'think'." >&2
    exit 1
    ;;
esac

EXP_NAME="${1:-${DEFAULT_EXP_NAME}}"
RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
RUNS_DIR="${RUNS_DIR:-${RL_ROOT}/runs}"
SEC="/mnt/devpod-home/yzwliam/.secrets-sap3"
VF_CONFIG="${VF_CONFIG:-${RL_ROOT}/seta-tasks/${DEFAULT_VF_CONFIG_NAME}}"
AENV_BIN="${AENV_BIN:-${RL_ROOT}/tools/agentenv/aenv}"

export TINKER_BASE_URL="${TINKER_BASE_URL:-http://127.0.0.1:26917}"
export TINKER_API_KEY="${TINKER_API_KEY:-tml-alidev1-seta-full}"
export E2B_API_KEY="$(cat "${SEC}/aenv-key")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

RENDERER_NAME="${RENDERER_NAME:-${DEFAULT_RENDERER}}"
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS:-${DEFAULT_CHAT_KWARGS}}"
LR="${LR:-${DEFAULT_LR}}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-${DEFAULT_LR_WARMUP_STEPS}}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.017}"
ADAM_BETA1="${ADAM_BETA1:-0.9}"
ADAM_BETA2="${ADAM_BETA2:-0.999}"
ADAM_EPS="${ADAM_EPS:-1e-8}"
GRAD_CLIP_NORM="${GRAD_CLIP_NORM:-1.0}"
LOSS_FN_CONFIG="${LOSS_FN_CONFIG:-${DEFAULT_LOSS_FN_CONFIG}}"
MIS_TOKEN_HIGH="${MIS_TOKEN_HIGH:-5.0}"
REMOVE_CONSTANT_REWARD_GROUPS="${REMOVE_CONSTANT_REWARD_GROUPS:-True}"
DYNAMIC_SAMPLING_REFILL="${DYNAMIC_SAMPLING_REFILL:-True}"
DYNAMIC_SAMPLING_MAX_GROUPS_MULTIPLIER="${DYNAMIC_SAMPLING_MAX_GROUPS_MULTIPLIER:-6}"
DYNAMIC_SAMPLING_MAX_INFLIGHT_GROUPS="${DYNAMIC_SAMPLING_MAX_INFLIGHT_GROUPS:-6}"
DYNAMIC_SAMPLING_MAX_STRAGGLER_REWINDS="${DYNAMIC_SAMPLING_MAX_STRAGGLER_REWINDS:-1}"
DROP_FAILED_TRAJECTORIES="${DROP_FAILED_TRAJECTORIES:-True}"
TURN_DISCOUNT="${TURN_DISCOUNT:-0.9}"
ADV_NORM="${ADV_NORM:-batch}"
NORMALIZE_LOSS_BY_ACTIVE_TOKENS="${NORMALIZE_LOSS_BY_ACTIVE_TOKENS:-True}"
MAX_STEPS="${MAX_STEPS:-300}"
NUM_EPOCHS="${NUM_EPOCHS:-6}"
MAX_TOKENS="${MAX_TOKENS:-${DEFAULT_MAX_TOKENS}}"
GROUPS_PER_BATCH="${GROUPS_PER_BATCH:-8}"
GROUP_SIZE="${GROUP_SIZE:-16}"
MAX_CONCURRENT_ROLLOUTS="${MAX_CONCURRENT_ROLLOUTS:-64}"
SAVE_EVERY="${SAVE_EVERY:-10}"
SEED="${SEED:-42}"
DETERMINISTIC="${DETERMINISTIC:-False}"
BEHAVIOR_IF_LOG_DIR_EXISTS="${BEHAVIOR_IF_LOG_DIR_EXISTS:-resume}"

RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
mkdir -p "${RUN_DIR}/logs"

# 1. Preflight checks
if [ ! -x "${AENV_BIN}" ]; then
  echo "ERROR: AgentENV CLI not executable at ${AENV_BIN}" >&2
  exit 1
fi
if [ ! -f "${VF_CONFIG}" ]; then
  echo "ERROR: Audited SETA config not found at ${VF_CONFIG}. Run prepare_seta_env.py first." >&2
  exit 1
fi

# 2. Ensure sap3 forward (28300->18300) + reverse (28303->28301) SSH tunnel is alive
if ! curl -sf -m 3 http://127.0.0.1:28300/health >/dev/null 2>&1; then
  echo "Starting sap3 AgentENV SSH tunnel (28300->18300, 28303->28301)..."
  pkill -f "[a]gentenv_sap3_ed25519" 2>/dev/null || true
  nohup ssh -F /dev/null -NT \
    -o ExitOnForwardFailure=yes \
    -o IdentitiesOnly=yes \
    -o ServerAliveInterval=20 \
    -o ServerAliveCountMax=3 \
    -o UserKnownHostsFile="${SEC}/known_hosts" \
    -i "${SEC}/agentenv_sap3_ed25519" \
    -p 15013 \
    -L 127.0.0.1:28300:127.0.0.1:18300 \
    -R 192.168.200.15:28303:127.0.0.1:28301 \
    yzw@117.74.64.224 </dev/null >/tmp/sap3_tunnel.log 2>&1 &
  sleep 2
fi

curl -sf -m 5 "${TINKER_BASE_URL}/api/v1/healthz" >/dev/null || { echo "ERROR: Miles gateway ${TINKER_BASE_URL} unreachable" >&2; exit 1; }
curl -sf -m 5 http://127.0.0.1:28300/health >/dev/null || { echo "ERROR: sap3 AgentENV 28300 unreachable" >&2; exit 1; }

# Verify Miles server is actually in Full-FT mode serving Qwen/Qwen3-8B
/usr/local/bin/py-tinker -c "
import json, urllib.request
data = json.loads(urllib.request.urlopen('${TINKER_BASE_URL}/api/v1/server_config', timeout=5).read())
t = data.get('tinker', {})
topo = data.get('topology', {})
print('  SERVER_MODE :', t.get('training_mode'), '| base_model:', t.get('base_model'), '| max_tokens_per_sample:', t.get('max_tokens_per_sample'))
print('  TOPOLOGY    :', topo)
assert t.get('training_mode') == 'full_ft', f'Expected full_ft server, got {t.get(\"training_mode\")}'
assert t.get('base_model') == 'Qwen/Qwen3-8B', f'Expected Qwen/Qwen3-8B server, got {t.get(\"base_model\")}'
"

echo "=== Starting 4-Node Qwen3-8B Full-FT SETA-Env RL Client (MODE=${MODE}) ==="
echo "  EXP_NAME   : ${EXP_NAME}"
echo "  TEMPLATE   : renderer=${RENDERER_NAME}, chat_template_kwargs=${CHAT_TEMPLATE_KWARGS}, max_tokens=${MAX_TOKENS}"
echo "  VF_CONFIG  : ${VF_CONFIG}"
echo "  AENV_BIN   : ${AENV_BIN} ($(${AENV_BIN} --version 2>/dev/null || echo unknown))"
echo "  OPTIM      : LR=${LR} (warmup=${LR_WARMUP_STEPS} steps), WD=${WEIGHT_DECAY}, beta1=${ADAM_BETA1}, beta2=${ADAM_BETA2}, eps=${ADAM_EPS}, grad_clip=${GRAD_CLIP_NORM}"
echo "  PPO/IS     : loss_fn=ppo, loss_fn_config=${LOSS_FN_CONFIG}, mis_token_high=${MIS_TOKEN_HIGH}, KL=0.0, LORA_RANK=0 (Full-FT)"
echo "  GUARDRAILS : filter_uniform=${REMOVE_CONSTANT_REWARD_GROUPS}, dynamic_refill=${DYNAMIC_SAMPLING_REFILL} (pool=${DYNAMIC_SAMPLING_MAX_INFLIGHT_GROUPS}, max=${DYNAMIC_SAMPLING_MAX_GROUPS_MULTIPLIER}x, max_rewinds=${DYNAMIC_SAMPLING_MAX_STRAGGLER_REWINDS}), drop_failed=${DROP_FAILED_TRAJECTORIES}, turn_discount=${TURN_DISCOUNT}, adv_norm=${ADV_NORM}, token_mean_loss=${NORMALIZE_LOSS_BY_ACTIVE_TOKENS}"
echo "  BATCH      : ${GROUPS_PER_BATCH} groups x ${GROUP_SIZE} = $((GROUPS_PER_BATCH * GROUP_SIZE)) episodes/step (max_concurrent=${MAX_CONCURRENT_ROLLOUTS})"
echo "  RUN_DIR    : ${RUN_DIR}"

cd "${RL_ROOT}/tinker-cookbook"

exec /usr/local/bin/py-tinker -u -m tinker_cookbook.recipes.verifiers_rl.train \
  model_name=Qwen/Qwen3-8B \
  tokenizer_path=/models/Qwen3-8B \
  renderer_name="${RENDERER_NAME}" \
  chat_template_kwargs="${CHAT_TEMPLATE_KWARGS}" \
  temperature=1.0 \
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
  loss_fn=ppo \
  loss_fn_config="${LOSS_FN_CONFIG}" \
  mis_token_high="${MIS_TOKEN_HIGH}" \
  kl_penalty_coef=0.0 \
  remove_constant_reward_groups="${REMOVE_CONSTANT_REWARD_GROUPS}" \
  dynamic_sampling_refill="${DYNAMIC_SAMPLING_REFILL}" \
  dynamic_sampling_max_groups_multiplier="${DYNAMIC_SAMPLING_MAX_GROUPS_MULTIPLIER}" \
  dynamic_sampling_max_inflight_groups="${DYNAMIC_SAMPLING_MAX_INFLIGHT_GROUPS}" \
  dynamic_sampling_max_straggler_rewinds="${DYNAMIC_SAMPLING_MAX_STRAGGLER_REWINDS}" \
  drop_failed_trajectories="${DROP_FAILED_TRAJECTORIES}" \
  turn_discount="${TURN_DISCOUNT}" \
  adv_norm="${ADV_NORM}" \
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
  seed="${SEED}" \
  deterministic="${DETERMINISTIC}" \
  save_run_fingerprint=True \
  behavior_if_log_dir_exists="${BEHAVIOR_IF_LOG_DIR_EXISTS}" \
  log_path="${RUN_DIR}"

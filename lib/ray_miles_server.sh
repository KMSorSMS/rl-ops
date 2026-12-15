#!/usr/bin/env bash
# Shared 4-node Ray + Miles Full-FT Tinker server bootstrap library.
# Sourced by seta/launch_tinker_server.sh after loading a model profile.

rlops_launch_miles_tinker_server() {
  local exp_name="$1"
  local run_dir="${RUNS_DIR}/${exp_name}"
  # Keep server stdout/stderr on node-local disk by default so shared-NFS
  # checkpoint dumps (100+ GB) cannot stall uvicorn HTTP/heartbeat writes.
  local log_file="${SERVER_LOG_FILE:-/tmp/rl-ops-logs-${USER:-$(id -u)}/${exp_name}/trainer_server.log}"

  local port="${PORT:-26917}"
  local num_gpus_per_node="${NUM_GPUS_PER_NODE:-8}"
  local actor_num_nodes="${ACTOR_NUM_NODES:-2}"
  local actor_num_gpus_per_node="${ACTOR_NUM_GPUS_PER_NODE:-8}"
  # Multi-node Megatron torch_dist saves/loads and Miles commit_staged_checkpoint
  # require a shared filesystem visible to all trainer ranks AND the gateway host.
  # /models is node-local NVMe, so multi-node actors default to shared NFS.
  local default_ckpt_root="/models/.ckpts-${exp_name}"
  if (( actor_num_nodes > 1 )); then
    default_ckpt_root="${RL_ROOT}/ckpts/${exp_name}"
  fi
  local ckpt_root="${CKPT_ROOT:-${default_ckpt_root}}"
  local rollout_num_gpus="${ROLLOUT_NUM_GPUS:-16}"
  local rollout_num_gpus_per_engine="${ROLLOUT_NUM_GPUS_PER_ENGINE:-2}"
  local actor_tp="${ACTOR_TP:-2}"
  local actor_pp="${ACTOR_PP:-1}"
  local actor_cp="${ACTOR_CP:-2}"
  local expected_trainer_gpus="${EXPECTED_TRAINER_GPUS:-$((actor_num_nodes * actor_num_gpus_per_node))}"
  local expected_sampler_gpus="${EXPECTED_SAMPLER_GPUS:-${rollout_num_gpus}}"
  local expected_gpus="${EXPECTED_GPUS:-$((expected_trainer_gpus + expected_sampler_gpus))}"

  local lr="${LR:-1.7e-5}"
  local weight_decay="${WEIGHT_DECAY:-0.017}"
  local adam_beta1="${ADAM_BETA1:-0.9}"
  local adam_beta2="${ADAM_BETA2:-0.999}"
  local adam_eps="${ADAM_EPS:-1e-8}"
  local max_tokens_per_gpu="${MAX_TOKENS_PER_GPU:-20480}"
  local sglang_ctx_len="${SGLANG_CTX_LEN:-40960}"
  local sglang_max_total_tokens="${SGLANG_MAX_TOTAL_TOKENS:-262144}"
  local sglang_mem_fraction_static="${SGLANG_MEM_FRACTION_STATIC:-0.78}"
  local sglang_max_running_requests="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
  local tinker_deterministic="${TINKER_DETERMINISTIC:-0}"
  local disable_radix_cache="${DISABLE_RADIX_CACHE:-${tinker_deterministic}}"
  if [ "${tinker_deterministic}" = "1" ] && [ "${disable_radix_cache}" != "1" ]; then
    echo "WARNING: TINKER_DETERMINISTIC=1 forces --sglang-disable-radix-cache in Miles; overriding disable_radix_cache=1" >&2
    disable_radix_cache=1
  fi
  local healthz_polls="${HEALTHZ_POLLS:-180}"

  export PATH="/opt/sglang/bin:${PATH}"

  if ! python -c "
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(('127.0.0.1', int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()
" "${port}"; then
    echo "ERROR: 127.0.0.1:${port} is already in use; stop existing server first." >&2
    return 1
  fi

  mkdir -p "${run_dir}" "$(dirname "${log_file}")" "${ckpt_root}"
  export PYTHONPATH="${RL_ROOT}/miles:${RL_ROOT}/sglang/python:/root/Megatron-LM:${PYTHONPATH:-}"
  export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
  export MILES_RAY_GPU_ROLE_LABEL="${MILES_RAY_GPU_ROLE_LABEL:-miles_role}"
  export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
  local net_if
  net_if="${NET_IF:-$(ip -o -4 addr show 2>/dev/null | awk '$2 != "lo" && $4 !~ /^127\./ {print $2; exit}')}"
  net_if="${net_if:-eth0}"
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${net_if}}"
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${net_if}}"
  export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${net_if}}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  unset MASTER_ADDR
  export CUDA_DEVICE_MAX_CONNECTIONS=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export WANDB_MODE=disabled
  export NO_PROXY="*"
  export no_proxy="*"

  cd "${RL_ROOT}/miles"

  # 1. Fail-fast local code provenance check
  python -c "
import sys, miles.tinker.core.types as mt, miles_plugins as mp, sglang
rl_root = sys.argv[1]
exp_m = f'{rl_root}/miles/'
exp_s = f'{rl_root}/sglang/python/'
assert mt.__file__.startswith(exp_m), f'Wrong miles: {mt.__file__}'
assert mp.__file__.startswith(exp_m), f'Wrong miles_plugins: {mp.__file__}'
assert sglang.__file__.startswith(exp_s), f'Wrong sglang: {sglang.__file__}'
assert hasattr(mt.GatewayConfig, 'server_config'), 'miles missing /api/v1/server_config'
print(f'  MILES_PKG : {mt.__file__}')
print(f'  SGLANG_PKG: {sglang.__file__}')
" "${RL_ROOT}"

  # 2. Fail-fast Ray cluster, role label, and per-node model/code check
  python -c "
import os, sys, ray
rl_root, model_path = sys.argv[1], sys.argv[2]
exp_total, exp_trainer, exp_sampler = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ray.init(address=os.environ.get('RAY_ADDRESS', 'auto'), ignore_reinit_error=True, log_to_driver=False)
nodes = [n for n in ray.nodes() if n.get('Alive')]
total_gpus = int(ray.cluster_resources().get('GPU', 0))
role_key = os.environ['MILES_RAY_GPU_ROLE_LABEL']
role_gpus = {'trainer': 0, 'sampler': 0}
for n in nodes:
    g = int((n.get('Resources') or {}).get('GPU', 0))
    role = (n.get('Labels') or {}).get(role_key)
    if role in role_gpus:
        role_gpus[role] += g
print(f'  RAY_NODES : {len(nodes)} alive, total_gpus={total_gpus}, roles={role_gpus}')
assert total_gpus >= exp_total, f'Need >= {exp_total} GPUs in Ray, got {total_gpus}'
assert role_gpus['trainer'] >= exp_trainer, f'Need >= {exp_trainer} trainer GPUs ({role_key}=trainer), got {role_gpus}'
assert role_gpus['sampler'] >= exp_sampler, f'Need >= {exp_sampler} sampler GPUs ({role_key}=sampler), got {role_gpus}'

@ray.remote(num_cpus=0)
def _check_node_files(m_path):
    import socket
    from pathlib import Path
    import miles.tinker.core.types as mt, sglang
    return {
        'host': socket.gethostname(),
        'model_ok': (Path(m_path) / 'config.json').is_file(),
        'miles': mt.__file__,
        'sglang': sglang.__file__,
    }

checks = ray.get([
    _check_node_files.options(resources={f'node:{n[\"NodeManagerAddress\"]}': 0.001}).remote(model_path)
    for n in nodes
])
for c in checks:
    print('  NODE_CHECK:', c)
    assert c['model_ok'], f'Missing {model_path} on {c[\"host\"]}'
    assert c['miles'].startswith(f'{rl_root}/miles/'), f'Wrong miles on {c[\"host\"]}: {c[\"miles\"]}'
    assert c['sglang'].startswith(f'{rl_root}/sglang/python/'), f'Wrong sglang on {c[\"host\"]}: {c[\"sglang\"]}'
" "${RL_ROOT}" "${MODEL_PATH}" "${expected_gpus}" "${expected_trainer_gpus}" "${expected_sampler_gpus}"

  local dp_size=$(( (actor_num_nodes * actor_num_gpus_per_node) / (actor_tp * actor_pp * actor_cp) ))
  local num_engines=$(( rollout_num_gpus / rollout_num_gpus_per_engine ))
  local native_ctx=$(( max_tokens_per_gpu * actor_cp ))

  echo "=== Starting Miles Full-FT Tinker Server (${BASE_MODEL}) ==="
  echo "  PROFILE   : ${RLOPS_PROFILE_PATH:-custom}"
  echo "  EXP_NAME  : ${exp_name}"
  echo "  MODEL     : ${MODEL_PATH} (${BASE_MODEL}, type=${MODEL_TYPE})"
  echo "  TOPOLOGY  : Actor=${actor_num_nodes}x${actor_num_gpus_per_node} GPU (TP${actor_tp} x PP${actor_pp} x CP${actor_cp} = DP${dp_size}, max_tokens_per_gpu=${max_tokens_per_gpu} -> ${native_ctx})"
  echo "              Rollout=${rollout_num_gpus} GPU (${num_engines} x TP${rollout_num_gpus_per_engine} SGLang engines, ctx=${sglang_ctx_len}, deterministic=${tinker_deterministic}, disable_radix_cache=${disable_radix_cache})"
  echo "  OPTIM     : LR=${lr}, WD=${weight_decay}, beta1=${adam_beta1}, beta2=${adam_beta2}, eps=${adam_eps}, PORT=${port}"
  echo "  CKPT_ROOT : ${ckpt_root}"
  echo "  LOG_FILE  : ${log_file}"

  local model_args_text
  model_args_text=$(python "${RL_ROOT}/miles/miles/utils/external_utils/model_args_utils.py" "${MODEL_TYPE}")
  local -a model_args=()
  read -r -a model_args <<< "${model_args_text}"

  local -a extra_flags=()
  if [ "${tinker_deterministic}" = "1" ]; then
    extra_flags+=(--tinker-deterministic)
  fi
  if [ "${disable_radix_cache}" = "1" ]; then
    extra_flags+=(--sglang-disable-radix-cache)
  fi
  if (( actor_tp > 1 )); then
    extra_flags+=(--sequence-parallel)
  fi

  nohup python -u "${RL_ROOT}/miles/serve_tinker.py" \
    "${model_args[@]}" \
    --tinker-training-mode full_ft \
    --tinker-base-model "${BASE_MODEL}" \
    --tinker-server-host 127.0.0.1 \
    --tinker-server-port "${port}" \
    --tinker-checkpoint-root "${ckpt_root}" \
    "${extra_flags[@]}" \
    --multi-lora-n-adapters 0 \
    --hf-checkpoint "${MODEL_PATH}" \
    --megatron-to-hf-mode raw \
    --num-gpus-per-node "${num_gpus_per_node}" \
    --actor-num-nodes "${actor_num_nodes}" \
    --actor-num-gpus-per-node "${actor_num_gpus_per_node}" \
    --rollout-num-gpus "${rollout_num_gpus}" \
    --rollout-num-gpus-per-engine "${rollout_num_gpus_per_engine}" \
    --tensor-model-parallel-size "${actor_tp}" \
    --pipeline-model-parallel-size "${actor_pp}" \
    --context-parallel-size "${actor_cp}" \
    --expert-model-parallel-size 1 \
    --expert-tensor-parallel-size 1 \
    --bf16 \
    --optimizer adam \
    --lr "${lr}" \
    --weight-decay "${weight_decay}" \
    --adam-beta1 "${adam_beta1}" \
    --adam-beta2 "${adam_beta2}" \
    --adam-eps "${adam_eps}" \
    --optimizer-cpu-offload \
    --overlap-cpu-optimizer-d2h-h2d \
    --use-precision-aware-optimizer \
    --use-dynamic-batch-size \
    --max-tokens-per-gpu "${max_tokens_per_gpu}" \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1 \
    --qkv-format thd \
    --log-probs-chunk-size 256 \
    --no-gradient-accumulation-fusion \
    --accumulate-allreduce-grads-in-fp32 \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --attention-softmax-in-fp32 \
    --attention-backend flash \
    --pause-generation-mode retract \
    --sglang-tokenizer-path "${MODEL_PATH}" \
    --sglang-context-length "${sglang_ctx_len}" \
    --sglang-max-total-tokens "${sglang_max_total_tokens}" \
    --sglang-mem-fraction-static "${sglang_mem_fraction_static}" \
    --sglang-max-running-requests "${sglang_max_running_requests}" \
    --sglang-cuda-graph-backend-prefill disabled \
    --router-balance-abs-threshold 4 \
    --router-balance-rel-threshold 1.2 \
    --deploy-component all > "${log_file}" 2>&1 &

  local srv_pid=$!
  echo "${srv_pid}" > "${run_dir}/server.pid"
  echo "Server PID=${srv_pid}, waiting for healthz on :${port} (typically 2~6 min across 4 nodes)..."

  local i
  for i in $(seq 1 "${healthz_polls}"); do
    if ! kill -0 "${srv_pid}" 2>/dev/null; then
      echo "ERROR: Server exited early! Last 60 lines of ${log_file}:" >&2
      tail -n 60 "${log_file}" >&2
      return 1
    fi
    if curl -sf -m 5 "http://127.0.0.1:${port}/api/v1/healthz" >/dev/null 2>&1; then
      echo "SERVER READY after $((i * 5))s! (PID=${srv_pid}, http://127.0.0.1:${port})"
      return 0
    fi
    sleep 5
  done

  echo "ERROR: Timed out waiting for healthz! Tail of ${log_file}:" >&2
  tail -n 60 "${log_file}" >&2
  return 1
}

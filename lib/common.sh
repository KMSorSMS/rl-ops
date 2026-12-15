#!/usr/bin/env bash
# Shared utilities and parameterized cluster/sandbox helpers for rl-ops scripts.
# Source this file from launchers; do not execute directly.

rlops_repo_root() {
  local lib_dir
  lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  cd "${lib_dir}/.." && pwd
}

rlops_init_common_defaults() {
  export RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
  export RUNS_DIR="${RUNS_DIR:-${RL_ROOT}/runs}"
  export HF_HOME="${HF_HOME:-/models/.hf-cache}"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  export PY_TINKER_BIN="${PY_TINKER_BIN:-/usr/local/bin/py-tinker}"
  export AENV_BIN="${AENV_BIN:-${RL_ROOT}/tools/agentenv/aenv}"

  # Parameterized AgentENV / sandbox tunnel defaults (override via env for other clusters/users)
  export SAP3_SEC_DIR="${SAP3_SEC_DIR:-${SEC:-/mnt/devpod-home/yzwliam/.secrets-sap3}}"
  export SAP3_SSH_USER="${SAP3_SSH_USER:-yzw}"
  export SAP3_SSH_HOST="${SAP3_SSH_HOST:-117.74.64.224}"
  export SAP3_SSH_PORT="${SAP3_SSH_PORT:-15013}"
  export SAP3_SSH_KEY="${SAP3_SSH_KEY:-${SAP3_SEC_DIR}/agentenv_sap3_ed25519}"
  export SAP3_KNOWN_HOSTS="${SAP3_KNOWN_HOSTS:-${SAP3_SEC_DIR}/known_hosts}"
  export SAP3_API_KEY_FILE="${SAP3_API_KEY_FILE:-${SAP3_SEC_DIR}/aenv-key}"
  export SAP3_LOCAL_API_PORT="${SAP3_LOCAL_API_PORT:-28300}"
  export SAP3_REMOTE_API_PORT="${SAP3_REMOTE_API_PORT:-18300}"
  export SAP3_TUNNEL_BIND_IP="${SAP3_TUNNEL_BIND_IP:-192.168.200.15}"
  export SAP3_TUNNEL_REMOTE_PORT="${SAP3_TUNNEL_REMOTE_PORT:-${TUNNEL_REMOTE_PORT:-28303}}"
  export SAP3_TUNNEL_LOCAL_PORT="${SAP3_TUNNEL_LOCAL_PORT:-${TUNNEL_PORT:-28301}}"
}

rlops_load_profile() {
  local profile_spec="$1"
  local repo_root profile_path
  repo_root="$(rlops_repo_root)"
  if [ -f "${profile_spec}" ]; then
    profile_path="${profile_spec}"
  elif [ -f "${repo_root}/profiles/${profile_spec}.env" ]; then
    profile_path="${repo_root}/profiles/${profile_spec}.env"
  elif [ -f "${repo_root}/profiles/${profile_spec}" ]; then
    profile_path="${repo_root}/profiles/${profile_spec}"
  else
    echo "ERROR: Profile '${profile_spec}' not found under ${repo_root}/profiles/" >&2
    return 1
  fi
  # shellcheck disable=SC1090
  source "${profile_path}"
  export RLOPS_PROFILE_PATH="${profile_path}"
}

rlops_load_e2b_api_key() {
  if [ -n "${E2B_API_KEY:-}" ]; then
    export E2B_API_KEY
    return 0
  fi
  if [ ! -f "${SAP3_API_KEY_FILE}" ]; then
    echo "ERROR: E2B_API_KEY not set and key file missing at ${SAP3_API_KEY_FILE}" >&2
    return 1
  fi
  export E2B_API_KEY="$(cat "${SAP3_API_KEY_FILE}")"
}

rlops_ensure_sap3_tunnel() {
  local log_file="${1:-/tmp/sap3_tunnel.log}"
  local kill_existing="${2:-1}"
  local health_url="http://127.0.0.1:${SAP3_LOCAL_API_PORT}/health"

  if ! curl -sf -m 3 "${health_url}" >/dev/null 2>&1; then
    echo "Starting AgentENV SSH tunnel (${SAP3_LOCAL_API_PORT}->${SAP3_REMOTE_API_PORT}, ${SAP3_TUNNEL_REMOTE_PORT}->${SAP3_TUNNEL_LOCAL_PORT})..."
    if [ "${kill_existing}" = "1" ]; then
      local key_base
      key_base="$(basename "${SAP3_SSH_KEY}")"
      pkill -f "[${key_base:0:1}]${key_base:1}" 2>/dev/null || true
    fi
    nohup ssh -F /dev/null -NT \
      -o ExitOnForwardFailure=yes \
      -o IdentitiesOnly=yes \
      -o ServerAliveInterval=20 \
      -o ServerAliveCountMax=3 \
      -o UserKnownHostsFile="${SAP3_KNOWN_HOSTS}" \
      -i "${SAP3_SSH_KEY}" \
      -p "${SAP3_SSH_PORT}" \
      -L "127.0.0.1:${SAP3_LOCAL_API_PORT}:127.0.0.1:${SAP3_REMOTE_API_PORT}" \
      -R "${SAP3_TUNNEL_BIND_IP}:${SAP3_TUNNEL_REMOTE_PORT}:127.0.0.1:${SAP3_TUNNEL_LOCAL_PORT}" \
      "${SAP3_SSH_USER}@${SAP3_SSH_HOST}" </dev/null >"${log_file}" 2>&1 &
    sleep 2
  fi

  curl -sf -m 5 "${health_url}" >/dev/null || {
    echo "ERROR: AgentENV endpoint ${health_url} unreachable (see ${log_file})" >&2
    return 1
  }
}

rlops_verify_tinker_server() {
  local base_url="$1"
  local expected_mode="${2:-full_ft}"
  local expected_base_model="${3:-}"

  curl -sf -m 5 "${base_url}/api/v1/healthz" >/dev/null || {
    echo "ERROR: Miles gateway ${base_url} unreachable" >&2
    return 1
  }

  "${PY_TINKER_BIN}" -c "
import json, sys, urllib.request
base_url, exp_mode, exp_model = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.loads(urllib.request.urlopen(f'{base_url}/api/v1/server_config', timeout=5).read())
t = data.get('tinker', {})
topo = data.get('topology', {})
print('  SERVER_MODE :', t.get('training_mode'), '| base_model:', t.get('base_model'), '| max_tokens_per_sample:', t.get('max_tokens_per_sample'))
print('  TOPOLOGY    :', topo)
if exp_mode:
    assert t.get('training_mode') == exp_mode, f'Expected {exp_mode} server, got {t.get(\"training_mode\")}'
if exp_model:
    assert t.get('base_model') == exp_model, f'Expected {exp_model} server, got {t.get(\"base_model\")}'
" "${base_url}" "${expected_mode}" "${expected_base_model}"
}

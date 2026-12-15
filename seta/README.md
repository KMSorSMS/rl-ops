# 4-Node (32×H20) Official SETA-Env Full-FT Reproduction Runbook

Reproduces [`camel-ai/seta`](https://github.com/camel-ai/seta) (`scripts/miles/examples/qwen3_8_27b_grpo`, arXiv:2607.10891) on 4×8 H20 (96GB) nodes using our unified `miles/` + `sglang/` + `tinker-cookbook/` + `verifiers-agentenv` (`sap3`) + Prime-RL Dashboard stack, with zero ad-hoc container edits.

## Architecture

| Component | Configuration |
|---|---|
| **Trainer (2 nodes, 16×H20)** | `miles_role=trainer`, `TP=4 × PP=1 × CP=4 = DP=1`, `max_tokens_per_gpu=32768` → **`131072`** context, Full-FT (`lora_rank=0`), CPU optimizer offload |
| **Rollout (2 nodes, 16×H20)** | `miles_role=sampler`, `4 × TP4` SGLang engines (`384 GB/engine`), `sglang_context_length=163840` |
| **Dataset** | Full official `SETA-Env` (`SETA_Synth` + `SETA_Evolve`), audited via `prepare_seta_env.py` (excludes AppleDouble junk, nested fixture TOMLs, GPU tasks, and Docker Compose tasks) |
| **RL Hyperparams** | `groups_per_batch=16 × group_size=8 = 128`, `lr=1e-6`, `kl_penalty_coef=0.0`, `grad_clip_norm=1.0`, `temperature=1.0`, `max_tokens=32768`, Terminus-2 (`VF_CONTEXT_LIMIT=123072`; note Harbor `VF_SUMMARIZE_THRESHOLD` is **free tokens remaining** — set `0` to disable proactive summarization) |
| **Profiles & Shared Libs** | Declarative model profiles under `../profiles/*.env` (`qwen3_8b_seta_nothink`, `qwen3_8b_seta_think`, `qwen38_27b_seta`) + shared `../lib/{common,ray_miles_server}.sh` consumed by `launch_tinker_server.sh` & `launch_seta_client.sh` (legacy `start_4node_*.sh` kept as thin wrappers) |
| **Observability** | Automatic `GET /api/v1/server_config` → `run_fingerprint.json["server"]`, 7-dim RL diagnostics, full Traces, Prime-RL Dashboard |

## Step-by-Step Launch (once `node169 / 171 / 172 / 173` are all free)

### 1. Create / rebuild DevPods from cloud templates
Ensure all 4 GPU nodes use the latest `yzwliam-miles-h20-8gpu` template (editable `miles` + `sglang` + `MALLOC_ARENA_MAX=2`) and the CPU workbench on `node171` uses `yzwliam-miles-cpu` (includes `verifiers[harbor]`, `verifiers-agentenv`, and `$RL_ROOT/tools/agentenv` on `PATH`):

```bash
dp config launch yzwliam-miles-h20-8gpu --cluster alidev1 --node node169 --set NAME=rl-gpu-t1
dp config launch yzwliam-miles-h20-8gpu --cluster alidev1 --node node172 --set NAME=rl-gpu-s0
dp config launch yzwliam-miles-h20-8gpu --cluster alidev1 --node node173 --set NAME=rl-gpu-s1
# If yzwliam-rl-gpu / yzwliam-rl-cpu on node171 are outdated:
dp rebuild yzwliam-rl-gpu --cluster alidev1
dp rebuild yzwliam-rl-cpu --cluster alidev1
```

### 2. Ensure `/models/Qwen3.8-27B` exists on all 4 nodes
Check each new node (`node169/172/173`); if `/models/Qwen3.8-27B` is missing, download via ModelScope or `rsync` from `node171:/models/Qwen3.8-27B`.

### 3. Form the 4-node Ray cluster (32 GPUs)
```bash
# On node171 (yzwliam-rl-gpu, head + trainer-0):
HEAD_IP=$(hostname -I | awk '{print $1}')
bash "$RL_ROOT/rl-ops/seta/start_4node_ray.sh" head "$HEAD_IP" trainer

# On node169 (trainer-1):
bash "$RL_ROOT/rl-ops/seta/start_4node_ray.sh" worker "$HEAD_IP" trainer

# On node172 & node173 (sampler-0 & sampler-1):
bash "$RL_ROOT/rl-ops/seta/start_4node_ray.sh" worker "$HEAD_IP" sampler

# Verify 32 GPUs on head node:
bash "$RL_ROOT/rl-ops/seta/start_4node_ray.sh" wait 32
```

### 4. Start the 4-node Miles Full-FT 131k server (on `node171` GPU Pod)
```bash
bash "$RL_ROOT/rl-ops/seta/start_4node_seta_server.sh" exp-qwen38-27b-fullft-seta-4node-01
```
*(Automatically verifies `miles`, `miles_plugins`, `sglang`, `/models/Qwen3.8-27B` on all 4 nodes, and 16 trainer + 16 sampler GPUs before launching.)*

### 5. Start the SETA-Env RL client (on `node171` CPU Pod `yzwliam-rl-cpu`)
```bash
bash "$RL_ROOT/rl-ops/seta/start_4node_seta_client.sh" exp-qwen38-27b-fullft-seta-4node-01
```

---

## Qwen3-8B Full-FT SETA Paper Reproduction + Terminal-Bench 2.0 Evaluation

Directly reproduces CAMEL-AI SETA (`arXiv:2607.10891`, `camel-ai/Qwen3-8B-SETA-Env-RL`, Terminal-Bench 2.0 `3.1% -> 12.0%`):

### 1. Train Qwen3-8B Full-FT on 4×8 H20 (`save_every=10`)

Supports two audited recipes via `MODE`:
- **Route 1 (`MODE=nothink`, default — Strict SETA Paper Table 9 / AReaL non-thinking)**:
  `enable_thinking=false`, `max_tokens=10240`, `28k ctx / 30 turns` (`VF_SUMMARIZE_THRESHOLD=0`, no proactive summarization), `LR=1.7e-5` (5-step warmup matching `run_train.sh` -> `config_train_remote_seta_v2.yaml`), `clip=[0.6, 1.4]`, `mis_token_high=5.0`, `filter_uniform=True`, `dynamic_sampling_refill=True` (pool=12, 64 sandboxes), `drop_failed=True`, `turn_discount=0.9`, `adv_baseline=batch_token_mean` + `adv_std_norm=batch` (raw causal return -> turn discount -> batch z-score), `normalize_loss_by_active_tokens=True`.
- **Route 2 (`MODE=think` — Miles + Terminus-2 thinking)**:
  `enable_thinking=true`, `max_tokens=16384`, `36k ctx / 32 turns`, `LR=2e-6` (3-step warmup), `clip=[0.8, 1.28]`, `mis_token_high=5.0`, plus the same guardrails (`filter_uniform`, `drop_failed`, `turn_discount=0.9`, `adv_baseline=batch_token_mean`, `adv_std_norm=batch`, `normalize_loss_by_active_tokens=True`).

*(Override orthogonal advantage axes on any profile without editing scripts: e.g. `ADV_BASELINE=group_mean ADV_STD_NORM=batch` for DAPO/REINFORCE++-baseline, `ADV_BASELINE=group_loo ADV_STD_NORM=none` for RLOO, or `ADV_NORM=group` for GRPO.)*

```bash
# GPU head node (node171): Actor DP=4 (TP2xPP1xCP2), Rollout 8xTP2 SGLang (40k ctx, radix cache enabled when deterministic=0)
bash "$RL_ROOT/rl-ops/seta/start_4node_qwen3_8b_seta_server.sh" exp-qwen3-8b-fullft-seta-nothink-01

# CPU pod (yzwliam-rl-cpu) — Route 1 (Paper Table 9 non-thinking, faster):
MODE=nothink bash "$RL_ROOT/rl-ops/seta/start_4node_qwen3_8b_seta_client.sh" exp-qwen3-8b-fullft-seta-nothink-01

# CPU pod (yzwliam-rl-cpu) — Route 2 (Thinking mode):
MODE=think bash "$RL_ROOT/rl-ops/seta/start_4node_qwen3_8b_seta_client.sh" exp-qwen3-8b-fullft-seta-think-01
```

### 2. Export Full-FT Megatron Checkpoint → HuggingFace Safetensors (100% CPU, zero GPU contention)
```bash
# List saved steps on node171 GPU Pod:
/opt/sglang/bin/python "$RL_ROOT/rl-ops/seta/export_fullft_ckpt_to_hf.py" \
  --run-name exp-qwen3-8b-fullft-seta-4node-01 --list-steps

# Export step 10 (or 20 / 30) to /models/hf-exports/... with built-in key/NaN/L2-delta verification:
/opt/sglang/bin/python "$RL_ROOT/rl-ops/seta/export_fullft_ckpt_to_hf.py" \
  --run-name exp-qwen3-8b-fullft-seta-4node-01 --step 10
```

### 3. Evaluate Base Qwen3-8B vs RL Checkpoints on Terminal-Bench 2.0 (89 official tasks)
```bash
# Step A (once, on yzwliam-rl-cpu): audit 89 official Terminal-Bench 2.0 tasks & build vf-run TOML
/usr/local/bin/py-tinker "$RL_ROOT/rl-ops/seta/prepare_tb2_eval.py" \
  --download-if-missing \
  --output "$RL_ROOT/seta-tasks/alidev1-tb2-qwen3-8b.toml" \
  --validate-harbor

# Step B (on GPU pod): serve Base /models/Qwen3-8B (or exported /models/hf-exports/...-step000010)
bash "$RL_ROOT/rl-ops/seta/serve_eval_sglang.sh" /models/Qwen3-8B

# Step C (on yzwliam-rl-cpu): run full 89-task Terminal-Bench 2.0 benchmark (or LIMIT=2 for smoke test)
BASE_URL=http://127.0.0.1:8000/v1 bash "$RL_ROOT/rl-ops/seta/run_tb2_eval.sh" tb2-qwen3-8b-base

# Step D (compare Base vs RL checkpoints & per-task diff):
/usr/local/bin/py-tinker "$RL_ROOT/rl-ops/seta/summarize_tb2_eval.py" \
  "$RL_ROOT/evals/terminal-bench-2/tb2-qwen3-8b-base" \
  "$RL_ROOT/evals/terminal-bench-2/tb2-qwen3-8b-step000010"
```

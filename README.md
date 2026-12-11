# rl-ops

Cluster infrastructure, declarative DevPod templates, multi-node RL launch scripts, checkpoint exporters, and benchmark evaluators — cleanly decoupled from the 5 pure framework repositories:

| Repo (`$RL_ROOT/*`) | Role |
| --- | --- |
| **`rl-ops`** (this repo) | Cluster DevPod YAML templates, 4-node Ray/SETA launch scripts, CPU Megatron-to-HF exporter, Terminal-Bench 2.0 & Math eval harness |
| `miles` (`feat/tinker-full-ft`) | Pure RL training/rollout engine + Tinker Gateway + `/api/v1/server_config` |
| `sglang` (`sglang-miles`) | Pure inference engine fork |
| `tinker-cookbook` (`feat/determinism`) | Pure RL client recipes (`verifiers_rl`, `rl_train`) |
| `verifiers-agentenv` (`main`) | Pure Harbor / AgentENV sandbox runtime plugin |
| `prime-rl` (`dashboard-local`) | Pure RL observability Dashboard |

## Directory Layout

- `devpod/`: Declarative `alidev1` DevPod specs (`yzwliam-miles-h20-8gpu.yaml`, `yzwliam-miles-cpu.yaml`)
- `seta/`: 4-node 32×H20 SETA-Env RL (`Qwen3-8B` & `Qwen3.8-27B`), CPU Full-FT → HF exporter, and Terminal-Bench 2.0 (89 tasks) eval suite (see [`seta/README.md`](seta/README.md))
- `dapo_math/`: DAPO-Math-17k RL training launcher and MATH500 / AIME24 / AIME25 evaluator

## Quick Commands (`$RL_ROOT = /mnt/devpod-home/yzwliam/rl-prj`)

```bash
# 1. Sync cloud DevPod templates
dp config update yzwliam-miles-h20-8gpu --file "$RL_ROOT/rl-ops/devpod/yzwliam-miles-h20-8gpu.yaml"
dp config update yzwliam-miles-cpu      --file "$RL_ROOT/rl-ops/devpod/yzwliam-miles-cpu.yaml"

# 2. Launch 4-node Qwen3-8B Full-FT SETA-Env RL
bash "$RL_ROOT/rl-ops/seta/start_4node_qwen3_8b_seta_server.sh" exp-qwen3-8b-fullft-seta-4node-01
bash "$RL_ROOT/rl-ops/seta/start_4node_qwen3_8b_seta_client.sh" exp-qwen3-8b-fullft-seta-4node-01

# 3. Export Full-FT checkpoint to HuggingFace Safetensors on CPU (zero GPU usage)
/opt/sglang/bin/python "$RL_ROOT/rl-ops/seta/export_fullft_ckpt_to_hf.py" \
  --run-name exp-qwen3-8b-fullft-seta-4node-01 --step 10

# 4. Evaluate Base Qwen3-8B vs RL Checkpoints on Terminal-Bench 2.0 (89 official tasks)
bash "$RL_ROOT/rl-ops/seta/serve_eval_sglang.sh" /models/Qwen3-8B
BASE_URL=http://127.0.0.1:8000/v1 bash "$RL_ROOT/rl-ops/seta/run_tb2_eval.sh" tb2-qwen3-8b-base
```

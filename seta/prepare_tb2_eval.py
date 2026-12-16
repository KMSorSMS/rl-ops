#!/usr/bin/env python3
"""Prepare and audit a declarative Terminal-Bench 2.0 evaluation config for vf-run.

Reuses the exact ``verifiers-agentenv`` + ``sap3`` AgentENV + ``shell`` / ``terminus-2``
stack used during Qwen3-8B Full-FT SETA-Env RL training so Base vs RL Checkpoint
comparisons on Terminal-Bench 2.0 (89 official tasks; CAMEL-AI SETA paper baseline
3.1% -> mean 10.7%, best 12.0%) are 100% apples-to-apples.

Usage:
    # Audit local Terminal-Bench 2.0 tasks and write vf-run TOML config
    /usr/local/bin/py-tinker prepare_tb2_eval.py \\
        --tasks-root /mnt/devpod-home/yzwliam/rl-prj/data/eval/terminal-bench-2/terminal-bench-2 \\
        --output /mnt/devpod-home/yzwliam/rl-prj/seta-tasks/alidev1-tb2-qwen3-8b.toml \\
        --validate-harbor
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any


def parse_image_prefix_rewrites(entries: list[str]) -> dict[str, str]:
    rewrites: dict[str, str] = {}
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"Expected SRC=DST for --image-prefix-rewrite, got {raw!r}")
        src, dst = raw.split("=", 1)
        src, dst = src.strip(), dst.strip()
        if not src or not dst:
            raise ValueError(f"Empty source or target in --image-prefix-rewrite: {raw!r}")
        if any(ch.isspace() for ch in src) or any(ch.isspace() for ch in dst):
            raise ValueError(f"Whitespace is not allowed in --image-prefix-rewrite: {raw!r}")
        if src in rewrites:
            raise ValueError(f"Duplicate --image-prefix-rewrite source prefix: {src!r}")
        rewrites[src] = dst
    return rewrites


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(v) for v in val) + "]"
    if isinstance(val, dict):
        items = ", ".join(f"{json.dumps(str(k))} = {_toml_value(v)}" for k, v in val.items())
        return "{ " + items + " }"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def audit_tb2_tasks(tasks_root: Path) -> dict[str, Any]:
    root = tasks_root.resolve(strict=True)
    tasks: list[str] = []
    oci_count = 0
    dockerfile_count = 0
    gpu_tasks: list[str] = []
    compose_tasks: list[str] = []
    parse_errors: list[dict[str, str]] = []
    registries: dict[str, int] = {}

    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        toml_path = entry / "task.toml"
        if not toml_path.is_file():
            continue
        try:
            meta = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except Exception as exc:
            parse_errors.append({"task": entry.name, "error": f"{type(exc).__name__}: {exc}"})
            continue

        env_cfg = meta.get("environment") or {}
        if (env_cfg.get("gpus") or 0) > 0:
            gpu_tasks.append(entry.name)
            continue
        is_compose = (entry / "environment" / "docker-compose.yaml").is_file() or (
            entry / "tests" / "docker-compose.yaml"
        ).is_file()
        if is_compose:
            compose_tasks.append(entry.name)
            continue

        docker_image = env_cfg.get("docker_image")
        if docker_image:
            oci_count += 1
            prefix = docker_image.split("/")[0] if "/" in docker_image else "dockerhub"
            registries[prefix] = registries.get(prefix, 0) + 1
        elif (entry / "environment" / "Dockerfile").is_file():
            dockerfile_count += 1

        tasks.append(entry.name)

    tasks.sort()
    digest = hashlib.sha256("\n".join(tasks).encode("utf-8")).hexdigest()
    return {
        "tasks_root": str(root),
        "total_selected": len(tasks),
        "tasks": tasks,
        "oci_count": oci_count,
        "dockerfile_count": dockerfile_count,
        "registries": registries,
        "excluded_gpu": gpu_tasks,
        "excluded_compose": compose_tasks,
        "parse_errors": parse_errors,
        "tasks_sha256": digest,
    }


def render_vf_run_toml(
    *,
    local_tasks_dir: str,
    tasks: list[str],
    aenv_path: str,
    api_url: str,
    tunnel_url: str,
    tunnel_port: int,
    model_name: str,
    base_url: str,
    api_key_var: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    enable_thinking: bool | None = None,
    max_turns: int,
    context_limit: int,
    summarize_threshold: int,
    num_rollouts: int,
    max_concurrent: int,
    output_dir: str,
    build_timeout: int = 900,
    setup_timeout: float = 1800.0,
    rollout_timeout: float = 900.0,
    scoring_timeout: float = 600.0,
    episode_timeout: float = 3600.0,
    apt_mirror_root: str = "http://mirrors.huaweicloud.com",
    pypi_index_url: str = "https://mirrors.huaweicloud.com/repository/pypi/simple",
    stream_idle_timeout: int = 150,
    harness_id: str = "terminus-2",
    system_prompt_file: Path | None = None,
    max_total_tokens: int | None = None,
    command_timeout: float = 20.0,
    max_wait_seconds: float = 10.0,
    max_output_chars: int = 8000,
    max_parallel_tool_calls: int = 0,
    strip_prior_thinking: bool = False,
    image_prefix_rewrites: dict[str, str] | None = None,
) -> str:
    if not (0 < build_timeout <= 86400):
        raise ValueError(f"build_timeout must be in (0, 86400], got {build_timeout}")
    if max_parallel_tool_calls < 0:
        raise ValueError(f"max_parallel_tool_calls must be >= 0, got {max_parallel_tool_calls}")
    if max_parallel_tool_calls > 0 and harness_id != "shell":
        raise ValueError(
            f"max_parallel_tool_calls is only supported for harness_id='shell' (got {harness_id!r})"
        )
    if strip_prior_thinking and harness_id != "shell":
        raise ValueError(
            f"strip_prior_thinking is only supported for harness_id='shell' (got {harness_id!r})"
        )
    if max_total_tokens is not None and max_total_tokens <= 0:
        raise ValueError(f"max_total_tokens must be > 0 when set, got {max_total_tokens}")
    tasks_lines = ",\n".join(f"  {json.dumps(t)}" for t in tasks)
    system_prompt_line = (
        f"system_prompt = {_toml_value(str(system_prompt_file.resolve(strict=True)))}\n"
        if system_prompt_file is not None
        else ""
    )
    max_total_tokens_line = (
        f"max_total_tokens = {int(max_total_tokens)}\n"
        if max_total_tokens is not None and max_total_tokens > 0
        else ""
    )
    if harness_id == "shell":
        parallel_cap_line = (
            f"max_parallel_tool_calls = {int(max_parallel_tool_calls)}\n"
            if max_parallel_tool_calls > 0
            else ""
        )
        strip_think_line = "strip_prior_thinking = true\n" if strip_prior_thinking else ""
        harness_block = (
            "[env.agent.harness]\n"
            "id = \"shell\"\n"
            f"command_timeout = {float(command_timeout)}\n"
            f"max_wait_seconds = {float(max_wait_seconds)}\n"
            f"max_output_chars = {int(max_output_chars)}\n"
            f"{parallel_cap_line}"
            f"{strip_think_line}"
        )
        interception_block = "[env.interception]\ntype = \"server\"\n"
    elif harness_id == "terminus-2":
        harness_block = (
            "[env.agent.harness]\n"
            "id = \"terminus-2\"\n\n"
            "[env.agent.harness.env]\n"
            f"UV_INDEX_URL = {_toml_value(pypi_index_url)}\n"
            f"VF_CONTEXT_LIMIT = {_toml_value(str(context_limit))}\n"
            f"VF_SUMMARIZE_THRESHOLD = {_toml_value(str(summarize_threshold))}\n"
        )
        interception_block = (
            "[env.interception]\ntype = \"server\"\n\n"
            "[env.interception.tunnel]\n"
            "type = \"custom\"\n"
            f"url = {_toml_value(tunnel_url)}\n"
            f"port = {tunnel_port}\n"
        )
    else:
        raise ValueError(f"Unsupported harness_id: {harness_id!r}")
    chat_template_kwargs_line = (
        f"chat_template_kwargs = {{ enable_thinking = {_toml_value(enable_thinking)} }}\n"
        if enable_thinking is not None
        else ""
    )
    image_rewrites_block = ""
    if image_prefix_rewrites:
        rewrite_lines = "\n".join(
            f"{json.dumps(k)} = {_toml_value(v)}"
            for k, v in sorted(image_prefix_rewrites.items())
        )
        image_rewrites_block = f"\n[env.agent.runtime.image_prefix_rewrites]\n{rewrite_lines}\n"
    return f"""# Audited Terminal-Bench 2.0 (89 tasks) vf-run config for Qwen3-8B Base vs RL Checkpoint eval.
# Generated by prepare_tb2_eval.py — do not hand-edit task list.

model = {_toml_value(model_name)}
num_rollouts = {num_rollouts}
max_concurrent = {max_concurrent}
output_dir = {_toml_value(output_dir)}

[client]
type = "eval"
base_url = {_toml_value(base_url)}
api_key_var = {_toml_value(api_key_var)}

[sampling]
temperature = {temperature}
top_p = {top_p}
max_tokens = {max_tokens}
{chat_template_kwargs_line}
[env.taskset]
id = "verifiers-agentenv"
local_tasks_dir = {_toml_value(local_tasks_dir)}
{system_prompt_line}tasks = [
{tasks_lines}
]

[env.agent]
max_turns = {max_turns}
{max_total_tokens_line}

[env.agent.runtime]
type = "custom"
import_path = "verifiers_agentenv.runtime.AgentENVBackend"
api_url = {_toml_value(api_url)}
aenv = {_toml_value(aenv_path)}
terminal_only = true
ubuntu_apt_mirror = {_toml_value(apt_mirror_root.rstrip("/") + "/ubuntu")}
ubuntu_image = "public.ecr.aws/docker/library/ubuntu@sha256:9a04f13b3f80ef056361e30868593b1cfd2279fe19e4081cb93a90bf56819d6a"
build_timeout = {int(build_timeout)}
sandbox_timeout = {max(1800, int(episode_timeout))}
stream_idle_timeout = {stream_idle_timeout}
max_sandbox_lifetime = 7200
lease_warn_interval = 1800
{image_rewrites_block}
[env.agent.runtime.env]
APT_MIRROR_ROOT = {_toml_value(apt_mirror_root.rstrip("/"))}
PIP_INDEX_URL = {_toml_value(pypi_index_url)}
UV_INDEX_URL = {_toml_value(pypi_index_url)}
UV_PYTHON_INSTALL_MIRROR = "https://registry.npmmirror.com/-/binary/python-build-standalone"
UV_INSTALLER_GITHUB_BASE_URL = "https://gh-proxy.org/https://github.com"
RUSTUP_DIST_SERVER = "https://mirrors.ustc.edu.cn/rust-static"
RUSTUP_UPDATE_ROOT = "https://mirrors.ustc.edu.cn/rust-static/rustup"
npm_config_registry = "https://registry.npmmirror.com"
GOPROXY = "https://goproxy.cn,direct"

{harness_block}
{interception_block}

[env.agent.timeout]
setup = {float(setup_timeout)}
rollout = {float(rollout_timeout)}
scoring = {float(scoring_timeout)}

[env.timeout]
episode = {float(episode_timeout)}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit Terminal-Bench 2.0 vf-run TOML config.")
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path("/mnt/devpod-home/yzwliam/rl-prj/data/eval/terminal-bench-2/terminal-bench-2"),
        help="Directory containing Terminal-Bench 2.0 Harbor task directories.",
    )
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help="Download terminal-bench/terminal-bench-2 via harbor CLI if --tasks-root is absent.",
    )
    parser.add_argument(
        "--harbor-bin",
        default="/opt/venvs/tinker/bin/harbor",
        help="Path to harbor CLI binary.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output TOML path for vf-run @ <file>.",
    )
    parser.add_argument("--aenv", default="/mnt/devpod-home/yzwliam/rl-prj/tools/agentenv/aenv")
    parser.add_argument("--api-url", default="http://127.0.0.1:28300")
    parser.add_argument("--tunnel-url", default="http://192.168.200.15:28303")
    parser.add_argument("--tunnel-port", type=int, default=28301)
    parser.add_argument("--model-name", default="Qwen/Qwen3-8B")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-var", default="EVAL_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument(
        "--thinking-mode",
        choices=("default", "enable", "disable"),
        default="default",
        help="Chat template thinking kwarg: default omits chat_template_kwargs (native/soft /no_think), enable/disable passes enable_thinking=true/false.",
    )
    parser.add_argument("--max-turns", type=int, default=64)
    parser.add_argument("--context-limit", type=int, default=26624)
    parser.add_argument("--summarize-threshold", type=int, default=0)
    parser.add_argument("--num-rollouts", type=int, default=1)
    parser.add_argument("--max-concurrent", type=int, default=32)
    parser.add_argument("--build-timeout", type=int, default=900)
    parser.add_argument("--setup-timeout", type=float, default=1800.0)
    parser.add_argument("--rollout-timeout", type=float, default=900.0)
    parser.add_argument("--scoring-timeout", type=float, default=600.0)
    parser.add_argument("--episode-timeout", type=float, default=3600.0)
    parser.add_argument("--apt-mirror-root", default="http://mirrors.huaweicloud.com")
    parser.add_argument("--pypi-index-url", default="https://mirrors.huaweicloud.com/repository/pypi/simple")
    parser.add_argument("--stream-idle-timeout", type=int, default=150)
    parser.add_argument("--harness-id", choices=("terminus-2", "shell"), default="terminus-2")
    parser.add_argument("--system-prompt-file", type=Path, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=0)
    parser.add_argument("--command-timeout", type=float, default=20.0)
    parser.add_argument("--max-wait-seconds", type=float, default=10.0)
    parser.add_argument("--max-output-chars", type=int, default=8000)
    parser.add_argument(
        "--max-parallel-tool-calls",
        type=int,
        default=0,
        help="Cap parallel tool calls per turn for shell harness (0 = unlimited).",
    )
    parser.add_argument(
        "--strip-prior-thinking",
        action="store_true",
        help="Strip prior assistant <think> blocks and reasoning fields from shell harness history.",
    )
    parser.add_argument(
        "--image-prefix-rewrite",
        action="append",
        default=[],
        metavar="SRC=DST",
        help="Repeatable OCI/Dockerfile image prefix rewrite (e.g. alexgshaw/=docker.1ms.run/alexgshaw/).",
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/devpod-home/yzwliam/rl-prj/evals/terminal-bench-2",
        help="Default vf-run output_dir for traces and configs.",
    )
    parser.add_argument(
        "--validate-harbor",
        action="store_true",
        help="Validate every Terminal-Bench 2.0 task through verifiers-agentenv loader.",
    )
    args = parser.parse_args()

    if not args.tasks_root.is_dir():
        if not args.download_if_missing:
            raise FileNotFoundError(
                f"Terminal-Bench 2.0 dir not found: {args.tasks_root} (pass --download-if-missing to fetch via harbor)"
            )
        parent = args.tasks_root.parent
        parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [args.harbor_bin, "download", "terminal-bench/terminal-bench-2", "-o", str(parent)],
            check=True,
        )

    report = audit_tb2_tasks(args.tasks_root)
    if report["total_selected"] == 0:
        raise RuntimeError(f"No valid Harbor tasks found under {args.tasks_root}")

    if args.max_total_tokens < 0:
        raise ValueError(f"--max-total-tokens must be >= 0, got {args.max_total_tokens}")
    image_prefix_rewrites = parse_image_prefix_rewrites(args.image_prefix_rewrite)

    enable_thinking = {"default": None, "enable": True, "disable": False}[args.thinking_mode]
    toml_text = render_vf_run_toml(
        local_tasks_dir=report["tasks_root"],
        tasks=report["tasks"],
        aenv_path=args.aenv,
        api_url=args.api_url,
        tunnel_url=args.tunnel_url,
        tunnel_port=args.tunnel_port,
        model_name=args.model_name,
        base_url=args.base_url,
        api_key_var=args.api_key_var,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        enable_thinking=enable_thinking,
        max_turns=args.max_turns,
        context_limit=args.context_limit,
        summarize_threshold=args.summarize_threshold,
        num_rollouts=args.num_rollouts,
        max_concurrent=args.max_concurrent,
        output_dir=args.output_dir,
        build_timeout=args.build_timeout,
        setup_timeout=args.setup_timeout,
        rollout_timeout=args.rollout_timeout,
        scoring_timeout=args.scoring_timeout,
        episode_timeout=args.episode_timeout,
        apt_mirror_root=args.apt_mirror_root,
        pypi_index_url=args.pypi_index_url,
        stream_idle_timeout=args.stream_idle_timeout,
        harness_id=args.harness_id,
        system_prompt_file=args.system_prompt_file,
        max_total_tokens=args.max_total_tokens if args.max_total_tokens > 0 else None,
        command_timeout=args.command_timeout,
        max_wait_seconds=args.max_wait_seconds,
        max_output_chars=args.max_output_chars,
        max_parallel_tool_calls=args.max_parallel_tool_calls,
        strip_prior_thinking=args.strip_prior_thinking,
        image_prefix_rewrites=image_prefix_rewrites,
    )

    if args.validate_harbor:
        parsed = tomllib.loads(toml_text)
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import load_vf_env

        env = load_vf_env("verifiers-agentenv", parsed["env"])
        loaded = list(env.taskset.load())
        if len(loaded) != report["total_selected"]:
            raise RuntimeError(
                f"Taskset count mismatch: expected {report['total_selected']}, loaded {len(loaded)}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(toml_text, encoding="utf-8")

    summary_path = args.output.with_suffix(".summary.json")
    summary = {k: v for k, v in report.items() if k != "tasks"}
    summary.update(
        {
            "config_path": str(args.output.resolve()),
            "model_name": args.model_name,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "thinking_mode": args.thinking_mode,
            "enable_thinking": enable_thinking,
            "max_turns": args.max_turns,
            "harness_id": args.harness_id,
            "max_total_tokens": args.max_total_tokens if args.max_total_tokens > 0 else None,
            "max_parallel_tool_calls": args.max_parallel_tool_calls,
            "strip_prior_thinking": args.strip_prior_thinking,
            "image_prefix_rewrites": image_prefix_rewrites,
            "context_limit": args.context_limit,
            "summarize_threshold": args.summarize_threshold,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

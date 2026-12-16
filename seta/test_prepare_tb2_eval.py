"""Unit tests for prepare_tb2_eval.py."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_tb2_eval import parse_image_prefix_rewrites, render_vf_run_toml


def test_parse_image_prefix_rewrites():
    assert parse_image_prefix_rewrites(["alexgshaw/=docker.1ms.run/alexgshaw/"]) == {
        "alexgshaw/": "docker.1ms.run/alexgshaw/"
    }
    for bad in (
        ["no-equals"],
        ["=dst"],
        ["src="],
        ["bad src/=dst/"],
        ["src/=bad dst/"],
        ["a/=x/", "a/=y/"],
    ):
        with pytest.raises(ValueError):
            parse_image_prefix_rewrites(bad)


def test_render_shell_nothink_toml_parses_cleanly(tmp_path: Path):
    prompt = tmp_path / "sys_prompt_base.md"
    prompt.write_text("system prompt\n", encoding="utf-8")

    raw = render_vf_run_toml(
        local_tasks_dir="/tmp/tb2",
        tasks=["adaptive-rejection-sampler", "build-pmars"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://192.168.200.15:28303",
        tunnel_port=28301,
        model_name="Qwen/Qwen3-8B",
        base_url="http://127.0.0.1:8000/v1",
        api_key_var="EVAL_API_KEY",
        temperature=1.0,
        top_p=1.0,
        max_tokens=10240,
        enable_thinking=False,
        max_turns=30,
        context_limit=24576,
        summarize_threshold=0,
        num_rollouts=1,
        max_concurrent=32,
        output_dir="/tmp/evals",
        harness_id="shell",
        system_prompt_file=prompt,
        max_total_tokens=24576,
        max_parallel_tool_calls=5,
        image_prefix_rewrites={"alexgshaw/": "docker.1ms.run/alexgshaw/"},
    )
    cfg = tomllib.loads(raw)
    assert cfg["sampling"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert cfg["env"]["agent"]["max_turns"] == 30
    assert cfg["env"]["agent"]["max_total_tokens"] == 24576
    assert cfg["env"]["agent"]["harness"] == {
        "id": "shell",
        "command_timeout": 20.0,
        "max_wait_seconds": 10.0,
        "max_output_chars": 8000,
        "max_parallel_tool_calls": 5,
    }
    assert cfg["env"]["agent"]["runtime"]["image_prefix_rewrites"] == {
        "alexgshaw/": "docker.1ms.run/alexgshaw/"
    }
    assert cfg["env"]["interception"] == {"type": "server"}
    assert "tunnel" not in cfg["env"]["interception"]
    assert cfg["env"]["taskset"]["system_prompt"] == str(prompt.resolve())


def test_render_terminus2_toml_preserves_tunnel():
    raw = render_vf_run_toml(
        local_tasks_dir="/tmp/tb2",
        tasks=["build-pmars"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://192.168.200.15:28303",
        tunnel_port=28301,
        model_name="Qwen/Qwen3-8B",
        base_url="http://127.0.0.1:8000/v1",
        api_key_var="EVAL_API_KEY",
        temperature=0.6,
        top_p=0.95,
        max_tokens=12288,
        enable_thinking=True,
        max_turns=64,
        context_limit=26624,
        summarize_threshold=0,
        num_rollouts=1,
        max_concurrent=32,
        output_dir="/tmp/evals",
        harness_id="terminus-2",
    )
    cfg = tomllib.loads(raw)
    assert cfg["sampling"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert cfg["env"]["agent"]["harness"]["id"] == "terminus-2"
    assert cfg["env"]["interception"]["tunnel"]["port"] == 28301
    assert "image_prefix_rewrites" not in cfg["env"]["agent"]["runtime"]


def test_render_rejects_invalid_parallel_cap_and_token_limits():
    base = dict(
        local_tasks_dir="/tmp/tb2",
        tasks=["build-pmars"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://192.168.200.15:28303",
        tunnel_port=28301,
        model_name="Qwen/Qwen3-8B",
        base_url="http://127.0.0.1:8000/v1",
        api_key_var="EVAL_API_KEY",
        temperature=1.0,
        top_p=1.0,
        max_tokens=10240,
        enable_thinking=False,
        max_turns=30,
        context_limit=24576,
        summarize_threshold=0,
        num_rollouts=1,
        max_concurrent=32,
        output_dir="/tmp/evals",
    )
    with pytest.raises(ValueError):
        render_vf_run_toml(**base, harness_id="shell", max_parallel_tool_calls=-1)
    with pytest.raises(ValueError):
        render_vf_run_toml(**base, harness_id="terminus-2", max_parallel_tool_calls=5)
    with pytest.raises(ValueError):
        render_vf_run_toml(**base, harness_id="shell", max_total_tokens=0)
    with pytest.raises(ValueError):
        render_vf_run_toml(**base, harness_id="shell", max_total_tokens=-100)


def test_render_default_thinking_mode_omits_chat_template_kwargs():
    raw = render_vf_run_toml(
        local_tasks_dir="/tmp/tb2",
        tasks=["nginx-request-logging"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://192.168.200.15:28303",
        tunnel_port=28301,
        model_name="Qwen/Qwen3-8B",
        base_url="http://127.0.0.1:8000/v1",
        api_key_var="EVAL_API_KEY",
        temperature=1.0,
        top_p=1.0,
        max_tokens=10240,
        enable_thinking=None,
        max_turns=30,
        context_limit=24576,
        summarize_threshold=0,
        num_rollouts=1,
        max_concurrent=32,
        output_dir="/tmp/evals",
        harness_id="shell",
        max_total_tokens=24576,
    )
    cfg = tomllib.loads(raw)
    assert "chat_template_kwargs" not in cfg["sampling"]


def test_strip_prior_thinking_flag_and_validation() -> None:
    kwargs = dict(
        local_tasks_dir="/tmp/tb2",
        tasks=["nginx-request-logging"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://192.168.200.15:28303",
        tunnel_port=28301,
        model_name="Qwen/Qwen3-8B",
        base_url="http://127.0.0.1:8000/v1",
        api_key_var="EVAL_API_KEY",
        temperature=1.0,
        top_p=1.0,
        max_tokens=10240,
        enable_thinking=None,
        max_turns=30,
        context_limit=24576,
        summarize_threshold=0,
        num_rollouts=1,
        max_concurrent=32,
        output_dir="/tmp/evals",
        harness_id="shell",
    )
    cfg_default = tomllib.loads(render_vf_run_toml(**kwargs))
    assert "strip_prior_thinking" not in cfg_default["env"]["agent"]["harness"]
    cfg_strip = tomllib.loads(render_vf_run_toml(**kwargs, strip_prior_thinking=True))
    assert cfg_strip["env"]["agent"]["harness"]["strip_prior_thinking"] is True
    with pytest.raises(ValueError, match="strip_prior_thinking"):
        render_vf_run_toml(**{**kwargs, "harness_id": "terminus-2"}, strip_prior_thinking=True)


def test_prepare_tb2_eval_cli_strip_prior_thinking_summary(tmp_path: Path, monkeypatch) -> None:
    import json
    import prepare_tb2_eval as mod

    task_dir = tmp_path / "tb2" / "t1"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
    (task_dir / "task.toml").write_text("[metadata]\nname = \"t1\"\n", encoding="utf-8")
    (task_dir / "instruction.md").write_text("do it\n", encoding="utf-8")
    (task_dir / "tests").mkdir()
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8")
    out_toml = tmp_path / "out.toml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_tb2_eval.py",
            "--tasks-root", str(tmp_path / "tb2"),
            "--output", str(out_toml),
            "--base-url", "http://127.0.0.1:8000/v1",
            "--output-dir", str(tmp_path / "runs"),
            "--harness-id", "shell",
            "--strip-prior-thinking",
            "--max-total-tokens", "0",
        ],
    )
    mod.main()
    cfg = tomllib.loads(out_toml.read_text(encoding="utf-8"))
    summary = json.loads(out_toml.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert cfg["env"]["agent"]["harness"]["strip_prior_thinking"] is True
    assert "max_total_tokens" not in cfg["env"]["agent"]
    assert summary["strip_prior_thinking"] is True
    assert summary["max_total_tokens"] is None

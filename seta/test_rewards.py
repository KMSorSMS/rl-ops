"""Unit tests for plugged SETA reward/metric hooks and prepare_seta_env config wiring."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_seta_env
import rewards
from verifiers.v1.configs.task import DecoratedFunctionConfig, RewardFunctionConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.task import Task, TaskConfig, TaskData
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.types import AssistantMessage, ToolCall, UserMessage
from verifiers.v1.utils.decorators import reward as vf_reward


def _make_trace(*parallel_counts: int, unsampled_count: int = 0) -> Trace:
    nodes: list[MessageNode] = [
        MessageNode(parent=None, message=UserMessage(content="solve it"), sampled=False)
    ]
    parent = 0
    if unsampled_count > 0:
        calls = [ToolCall(id=f"u{i}", name="shell_exec", arguments="{}") for i in range(unsampled_count)]
        nodes.append(
            MessageNode(
                parent=parent,
                message=AssistantMessage(content="", tool_calls=calls),
                sampled=False,
            )
        )
        parent = len(nodes) - 1
    for t_idx, n_calls in enumerate(parallel_counts):
        calls = [
            ToolCall(id=f"c{t_idx}_{i}", name="shell_exec", arguments="{}")
            for i in range(n_calls)
        ]
        nodes.append(
            MessageNode(
                parent=parent,
                message=AssistantMessage(content="", tool_calls=calls or None),
                sampled=True,
            )
        )
        parent = len(nodes) - 1
    return Trace(
        task=TraceTask(type="test", data=TaskData(name="t1", prompt="solve it")),
        agent=AgentInfo(config=AgentConfig()),
        nodes=nodes,
    )


@pytest.mark.asyncio
async def test_parallel_tool_call_penalty_matches_official_formula() -> None:
    assert await rewards.max_parallel_tool_calls(_make_trace()) == 0.0
    assert await rewards.parallel_tool_call_penalty(_make_trace()) == 0.0
    # Unsampled context turns must be ignored.
    assert await rewards.max_parallel_tool_calls(_make_trace(2, 5, unsampled_count=12)) == 5.0
    pen_5 = await rewards.parallel_tool_call_penalty(_make_trace(2, 5, unsampled_count=12))
    assert pen_5 == 0.0 and repr(pen_5) == "0.0"
    # 6 -> -0.05, 8 -> -0.15, 9+ -> capped at -0.20.
    assert await rewards.parallel_tool_call_penalty(_make_trace(6)) == pytest.approx(-0.05)
    assert await rewards.parallel_tool_call_penalty(_make_trace(3, 8, 2)) == pytest.approx(-0.15)
    assert await rewards.parallel_tool_call_penalty(_make_trace(12)) == pytest.approx(-0.2)


@pytest.mark.asyncio
async def test_plugged_parallel_penalty_integrates_with_verifiers_task_score() -> None:
    rewards_py = str(Path(rewards.__file__).resolve())

    class _DummyTask(Task[TaskData, dict, TaskConfig]):
        @vf_reward
        async def solved(self) -> dict[str, float]:
            return {"reward": 2.0}  # pass_ratio=1.0 + full_pass_bonus=1.0

    cfg = TaskConfig(
        metrics={
            "max_parallel_tool_calls": DecoratedFunctionConfig(
                fn=f"{rewards_py}:max_parallel_tool_calls"
            )
        },
        rewards={
            "parallel_tool_call_penalty": RewardFunctionConfig(
                fn=f"{rewards_py}:parallel_tool_call_penalty",
                weight=1.0,
            )
        },
    )
    task = _DummyTask(TaskData(name="t1", prompt="hi"), cfg)
    trace = _make_trace(7, 2)
    await task.score(trace, runtime=None, deployment=None)
    assert trace.metrics["max_parallel_tool_calls"] == 7.0
    assert trace.rewards["reward"].value == pytest.approx(2.0)
    assert trace.rewards["parallel_tool_call_penalty"].value == pytest.approx(-0.10)
    assert trace.reward == pytest.approx(1.90)


def test_build_vf_env_config_wires_parallel_limit_and_rustup_mirrors() -> None:
    cfg = prepare_seta_env.build_vf_env_config(
        local_tasks_dir="/tmp/tasks",
        tasks=["a"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://127.0.0.1:28303",
        tunnel_port=28301,
        max_turns=30,
        context_limit=24000,
        summarize_threshold=18000,
        harness_id="shell",
        reward_mode="pass_ratio",
        full_pass_bonus=1.0,
        max_parallel_tool_calls=5,
        parallel_penalty=True,
    )
    task_cfg = cfg["taskset"]["task"]
    assert task_cfg["full_pass_bonus"] == 1.0
    assert "parallel_tool_call_penalty" in task_cfg["rewards"]
    assert "max_parallel_tool_calls" in task_cfg["metrics"]
    assert cfg["agent"]["harness"]["max_parallel_tool_calls"] == 5
    env = cfg["agent"]["runtime"]["env"]
    assert "UV_DEFAULT_INDEX" not in env
    assert "PIP_EXTRA_INDEX_URL" not in env
    assert env["RUSTUP_DIST_SERVER"] == "https://mirrors.ustc.edu.cn/rust-static"
    assert env["RUSTUP_UPDATE_ROOT"] == "https://mirrors.ustc.edu.cn/rust-static/rustup"
    assert cfg["agent"]["runtime"]["image_prefix_rewrites"] == {"rocker/": "mirror.gcr.io/rocker/"}
    assert cfg["agent"]["runtime"]["build_url_rewrites"] == {
        "https://cloud.r-project.org": "https://mirrors.tuna.tsinghua.edu.cn/CRAN",
        "https://cran.r-project.org": "https://mirrors.tuna.tsinghua.edu.cn/CRAN",
        "https://registry.npmjs.org": "https://registry.npmmirror.com",
    }
    assert env["npm_config_registry"] == "https://registry.npmmirror.com"
    assert env["GOPROXY"] == "https://goproxy.cn,direct"
    assert cfg["agent"]["runtime"]["build_timeout"] == 900
    assert cfg["agent"]["timeout"]["setup"] == 1800.0


def test_check_profile_script_valid_and_broken_cases() -> None:
    # Valid POSIX export statements must NOT false-positive
    assert prepare_seta_env._check_profile_script("export FOO=bar # inline comment\n", "t") is None
    assert prepare_seta_env._check_profile_script("export FOO=bar; echo hi\n", "t") is None
    assert prepare_seta_env._check_profile_script("export FOO=bar && echo hi\n", "t") is None
    assert prepare_seta_env._check_profile_script("export A=1 B=2\nexport PATH=\"$PATH:/opt/bin\"\n", "t") is None
    assert prepare_seta_env._check_profile_script("export DEV_HOME=\"/opt/dev tools\"\n", "t") is None
    assert prepare_seta_env._check_profile_script("export PATH=$JAVA_HOME/bin:$PATH\nexport CXX=/usr/bin/g++-12\n", "t") is None

    # Broken POSIX / dash cases must be caught
    assert prepare_seta_env._check_profile_script(
        "export PATH=$PATH:/opt/dev tools/bin\n", "t"
    ) is not None
    assert prepare_seta_env._check_profile_script(
        'export PATH="/usr/games"\n', "t"
    ) is not None
    assert prepare_seta_env._check_profile_script(
        "if [ -d /opt ];\n  echo ok\nfi\n", "t"
    ) is not None
    assert prepare_seta_env._check_profile_script("set +H\n", "t") is not None


def test_detect_broken_login_profile_dockerfile_variants(tmp_path: Path) -> None:
    def _case(name: str, dockerfile: str, extra_files: dict[str, str] | None = None) -> str | None:
        tdir = tmp_path / name
        env_dir = tdir / "environment"
        env_dir.mkdir(parents=True)
        (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        for fname, body in (extra_files or {}).items():
            (env_dir / fname).write_text(body, encoding="utf-8")
        return prepare_seta_env._detect_broken_login_profile(tdir)

    # COPY with --chmod and trailing slash
    assert _case(
        "copy_flags_slash",
        "FROM ubuntu:24.04\nCOPY --chmod=644 bad.sh /etc/profile.d/\n",
        {"bad.sh": "export PATH=$PATH:/opt/dev tools/bin\n"},
    ) is not None

    # Heredoc before redirect
    assert _case(
        "heredoc_before_redir",
        "FROM ubuntu:24.04\nRUN cat << 'EOF' > /etc/profile.d/bad.sh\nexport PATH=/usr/games\nEOF\n",
    ) is not None

    # echo -e and printf '%s\n'
    assert _case(
        "echo_e",
        "FROM ubuntu:24.04\nRUN echo -e 'export PATH=/usr/games' > /etc/profile.d/p.sh\n",
    ) is not None
    assert _case(
        "printf_fmt",
        "FROM ubuntu:24.04\nRUN printf '%s\n' 'set +H' >> /etc/profile\n",
    ) is not None

    # Clean profile.d script passes
    assert _case(
        "clean",
        "FROM ubuntu:24.04\nRUN echo 'export FOO=bar # ok' > /etc/profile.d/ok.sh\n",
    ) is None


def test_prepare_tb2_eval_and_build_timeout_validation() -> None:
    import tomllib
    import prepare_tb2_eval

    with pytest.raises(ValueError):
        prepare_seta_env.build_vf_env_config(
            local_tasks_dir="/tmp/tasks",
            tasks=["a"],
            aenv_path="/tmp/aenv",
            api_url="http://127.0.0.1:28300",
            tunnel_url="http://127.0.0.1:28303",
            tunnel_port=28301,
            max_turns=30,
            context_limit=24000,
            summarize_threshold=0,
            build_timeout=0,
        )

    toml_text = prepare_tb2_eval.render_vf_run_toml(
        local_tasks_dir="/tmp/tb2",
        tasks=["t1"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://127.0.0.1:28303",
        tunnel_port=28301,
        model_name="Qwen/Qwen3-8B",
        base_url="http://127.0.0.1:8000/v1",
        api_key_var="EVAL_API_KEY",
        temperature=0.6,
        top_p=0.95,
        max_tokens=12288,
        enable_thinking=False,
        max_turns=64,
        context_limit=26624,
        summarize_threshold=0,
        num_rollouts=1,
        max_concurrent=32,
        output_dir="/tmp/out",
        harness_id="shell",
    )
    parsed = tomllib.loads(toml_text)
    rt = parsed["env"]["agent"]["runtime"]
    assert rt["build_timeout"] == 900
    assert parsed["env"]["agent"]["timeout"]["setup"] == 1800.0
    assert rt["env"]["npm_config_registry"] == "https://registry.npmmirror.com"
    assert rt["env"]["GOPROXY"] == "https://goproxy.cn,direct"
    assert rt["env"]["RUSTUP_DIST_SERVER"] == "https://mirrors.ustc.edu.cn/rust-static"

    with pytest.raises(ValueError):
        prepare_tb2_eval.render_vf_run_toml(
            local_tasks_dir="/tmp/tb2",
            tasks=["t1"],
            aenv_path="/tmp/aenv",
            api_url="http://127.0.0.1:28300",
            tunnel_url="http://127.0.0.1:28303",
            tunnel_port=28301,
            model_name="Qwen/Qwen3-8B",
            base_url="http://127.0.0.1:8000/v1",
            api_key_var="EVAL_API_KEY",
            temperature=0.6,
            top_p=0.95,
            max_tokens=12288,
            enable_thinking=False,
            max_turns=64,
            context_limit=26624,
            summarize_threshold=0,
            num_rollouts=1,
            max_concurrent=32,
            output_dir="/tmp/out",
            build_timeout=0,
        )

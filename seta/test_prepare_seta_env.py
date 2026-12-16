"""Unit tests for SETA-Env Step-3 evaluation CSV task filtering in prepare_seta_env."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_seta_env import (
    build_vf_env_config,
    filter_tasks_by_allowlist,
    filter_tasks_by_eval_csv,
    parse_dataset_caps,
    parse_id_rewrites,
    sample_tasks_per_dataset,
)  # noqa: E402


def _base_report(tasks: list[str], ds_map: dict[str, str] | None = None) -> dict:
    task_to_dataset = ds_map or {t: "SETA_Synth" for t in tasks}
    by_dataset: dict[str, int] = {}
    for ds in task_to_dataset.values():
        by_dataset[ds] = by_dataset.get(ds, 0) + 1
    return {
        "tasks": list(tasks),
        "by_dataset": by_dataset,
        "task_to_dataset": task_to_dataset,
        "tasks_sha256": "orig",
    }


def test_filter_tasks_official_rules_and_telemetry(tmp_path: Path) -> None:
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text(
        "task_id,traj_0,traj_1,traj_2\n"
        "t_keep,0.0,0.5,1.0\n"
        "t_hard,0.0,0.0,0.0\n"
        "t_hard_pen,-0.1,-0.2,-0.05\n"
        "t_easy,1.0,1.0,1.0\n"
        "t_easy_bonus,2.0,1.5,1.0\n"
        "t_blank,,,\n"
        "t_not_in_dataset,0.2,0.8,0.5\n",
        encoding="utf-8",
    )
    report = _base_report(
        ["t_keep", "t_hard", "t_hard_pen", "t_easy", "t_easy_bonus", "t_blank", "t_missing"],
        {
            "t_keep": "SETA_Synth",
            "t_hard": "SETA_Synth",
            "t_hard_pen": "SETA_Synth",
            "t_easy": "SETA_Evolve",
            "t_easy_bonus": "SETA_Evolve",
            "t_blank": "SETA_Synth",
            "t_missing": "SETA_Evolve",
        },
    )
    out = filter_tasks_by_eval_csv(
        report,
        [csv_path],
        drop_missing=True,
        drop_too_hard=True,
        drop_too_easy=True,
    )
    assert out["tasks"] == ["t_keep"]
    assert out["by_dataset"] == {"SETA_Synth": 1, "SETA_Evolve": 0}
    assert out["tasks_sha256"] != "orig"
    ef = out["eval_filter"]
    assert ef["csv_unique_tasks"] == 7
    assert ef["csv_unmatched_tasks"] == 1
    assert ef["dropped_missing"] == 2
    assert ef["dropped_too_hard"] == 2
    assert ef["dropped_too_easy"] == 2


def test_filter_tasks_utf8_bom_multi_csv_union_and_longest_prefix(tmp_path: Path) -> None:
    c1 = tmp_path / "c1.csv"
    c2 = tmp_path / "c2.csv"
    # UTF-8 BOM + overlapping rewrite prefixes: longer prefix "a_b_=" must win over "a_="
    c1.write_bytes(
        b"\xef\xbb\xbftask_id,traj_0\n"
        b"a_b_001,0.0\n"
        b"a_002,0.5\n"
    )
    c2.write_text(
        "task_id,traj_0\n"
        "a_b_001,0.5\n",
        encoding="utf-8",
    )
    rewrites = parse_id_rewrites(["a_=x_", "a_b_=y_"])
    assert rewrites == (("a_b_", "y_"), ("a_", "x_"))
    out = filter_tasks_by_eval_csv(
        _base_report(["y_001", "x_002", "other"]),
        [c1, c2],
        drop_missing=True,
        drop_too_hard=True,
        drop_too_easy=True,
        id_rewrites=rewrites,
    )
    assert out["tasks"] == ["y_001", "x_002"]


def test_filter_tasks_validation_and_collision_errors(tmp_path: Path) -> None:
    bad_hdr = tmp_path / "bad.csv"
    bad_hdr.write_text("id,score\nt1,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="traj_"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [bad_hdr], drop_missing=True)

    non_num = tmp_path / "non_num.csv"
    non_num.write_text("task_id,traj_0,traj_1\nt1,0.0,0.5x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-numeric"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [non_num], drop_too_hard=True)

    nan_csv = tmp_path / "nan.csv"
    nan_csv.write_text("task_id,traj_0\nt1,nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [nan_csv], drop_missing=True)

    dup_row = tmp_path / "dup.csv"
    dup_row.write_text("task_id,traj_0\nt1,0.2\nt1,0.8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate task_id"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [dup_row], drop_missing=True)

    collide = tmp_path / "collide.csv"
    collide.write_text("task_id,traj_0\np1_001,0.2\np2_001,0.8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="collision"):
        filter_tasks_by_eval_csv(
            _base_report(["t_001"]),
            [collide],
            drop_missing=True,
            id_rewrites=parse_id_rewrites(["p1_=t_", "p2_=t_"]),
        )

    all_dropped = tmp_path / "hard.csv"
    all_dropped.write_text("task_id,traj_0\nt1,0.0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="0 tasks"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [all_dropped], drop_too_hard=True)

    with pytest.raises(ValueError, match="at least one CSV"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [], drop_missing=True)
    with pytest.raises(ValueError, match="at least one of drop_"):
        filter_tasks_by_eval_csv(_base_report(["t1"]), [all_dropped])
    with pytest.raises(ValueError, match="task_to_dataset"):
        filter_tasks_by_eval_csv(
            {"tasks": ["t1"], "by_dataset": {"S": 1}},
            [tmp_path / "ok.csv"] if not (tmp_path / "ok.csv").write_text("task_id,traj_0\nt1,0.5\n", encoding="utf-8") else [tmp_path / "ok.csv"],
            drop_missing=True,
        )

    with pytest.raises(ValueError, match="OLD_PREFIX=NEW_PREFIX"):
        parse_id_rewrites(["no_equals"])
    with pytest.raises(ValueError, match="Duplicate"):
        parse_id_rewrites(["a_=b_", "a_=c_"])


def test_filter_tasks_by_allowlist_and_per_dataset_sampling(tmp_path: Path) -> None:
    report = _base_report(
        ["s1", "s2", "s3", "s4", "e1", "e2", "e3"],
        {
            "s1": "SETA_Synth",
            "s2": "SETA_Synth",
            "s3": "SETA_Synth",
            "s4": "SETA_Synth",
            "e1": "SETA_Evolve",
            "e2": "SETA_Evolve",
            "e3": "SETA_Evolve",
        },
    )
    a1 = tmp_path / "a1.txt"
    a2 = tmp_path / "a2.txt"
    a1.write_bytes(b"\xef\xbb\xbf# comment\n\ns1\ns2\ns3\nmissing_id\n")
    a2.write_text("e1\ne2\ne3\ns2\n", encoding="utf-8")
    filtered = filter_tasks_by_allowlist(report, [a1, a2])
    assert filtered["tasks"] == ["s1", "s2", "s3", "e1", "e2", "e3"]
    assert filtered["by_dataset"] == {"SETA_Synth": 3, "SETA_Evolve": 3}
    assert filtered["tasks_sha256"] != "orig"
    assert filtered["task_filter"]["allowlist_unique"] == 7
    assert filtered["task_filter"]["allowlist_unmatched"] == 1

    assert sample_tasks_per_dataset(filtered, {}, seed=7) is filtered
    all_kept = sample_tasks_per_dataset(filtered, {"SETA_Synth": 10, "SETA_Evolve": 10}, seed=7)
    assert all_kept["tasks"] == filtered["tasks"]

    caps = parse_dataset_caps(["SETA_Synth=2", "SETA_Evolve=1"])
    s_a = sample_tasks_per_dataset(filtered, caps, seed=7)
    s_b = sample_tasks_per_dataset(filtered, caps, seed=7)
    assert s_a["tasks"] == s_b["tasks"]
    assert s_a["by_dataset"] == {"SETA_Synth": 2, "SETA_Evolve": 1}
    assert s_a["tasks_sha256"] != filtered["tasks_sha256"]
    assert len(s_a["tasks"]) == 3
    assert [filtered["tasks"].index(t) for t in s_a["tasks"]] == sorted(
        filtered["tasks"].index(t) for t in s_a["tasks"]
    )

    for bad in (["no_eq"], ["=5"], ["S=0"], ["S=-1"], ["S=abc"], ["S=1", "S=2"]):
        with pytest.raises(ValueError):
            parse_dataset_caps(bad)
    with pytest.raises(ValueError, match="caps must be > 0"):
        sample_tasks_per_dataset(filtered, {"SETA_Synth": 0}, seed=1)
    with pytest.raises(ValueError, match="caps must be > 0"):
        sample_tasks_per_dataset(filtered, {"SETA_Synth": -2}, seed=1)
    with pytest.raises(ValueError, match="Unknown dataset"):
        sample_tasks_per_dataset(filtered, {"NoSuchDS": 1}, seed=1)
    empty_allow = tmp_path / "empty.txt"
    empty_allow.write_text("# only comments\nnonexistent\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="0 tasks"):
        filter_tasks_by_allowlist(report, [empty_allow])


def test_build_vf_env_config_shell_options_and_validation() -> None:
    base_kwargs = dict(
        local_tasks_dir="/tmp/seta",
        tasks=["SETA_Synth/t1"],
        aenv_path="/tmp/aenv",
        api_url="http://127.0.0.1:28300",
        tunnel_url="http://192.168.200.15:28303",
        tunnel_port=28301,
        max_turns=30,
        context_limit=32768,
        summarize_threshold=0,
        harness_id="shell",
    )
    cfg_default = build_vf_env_config(**base_kwargs)
    assert "strip_prior_thinking" not in cfg_default["agent"]["harness"]
    assert "max_parallel_tool_calls" not in cfg_default["agent"]["harness"]
    assert "max_total_tokens" not in cfg_default["agent"]

    cfg_strip = build_vf_env_config(
        **base_kwargs, strip_prior_thinking=True, max_parallel_tool_calls=5, max_total_tokens=24576
    )
    assert cfg_strip["agent"]["harness"]["strip_prior_thinking"] is True
    assert cfg_strip["agent"]["harness"]["max_parallel_tool_calls"] == 5
    assert cfg_strip["agent"]["max_total_tokens"] == 24576

    with pytest.raises(ValueError, match="strip_prior_thinking is only supported"):
        build_vf_env_config(**{**base_kwargs, "harness_id": "terminus-2"}, strip_prior_thinking=True)
    with pytest.raises(ValueError, match="max_parallel_tool_calls must be >= 0"):
        build_vf_env_config(**base_kwargs, max_parallel_tool_calls=-1)
    with pytest.raises(ValueError, match="max_parallel_tool_calls is only supported"):
        build_vf_env_config(**{**base_kwargs, "harness_id": "terminus-2"}, max_parallel_tool_calls=5)
    with pytest.raises(ValueError, match="max_total_tokens must be > 0"):
        build_vf_env_config(**base_kwargs, max_total_tokens=0)
    with pytest.raises(ValueError, match="max_total_tokens must be > 0"):
        build_vf_env_config(**base_kwargs, max_total_tokens=-10)


def test_prepare_seta_env_cli_strip_prior_thinking_summary(tmp_path: Path, monkeypatch) -> None:
    import json
    import prepare_seta_env as mod

    (tmp_path / "tasks" / "SETA_Evolve").mkdir(parents=True)
    task_dir = tmp_path / "tasks" / "SETA_Synth" / "t1"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
    (task_dir / "task.toml").write_text("[metadata]\nname = \"t1\"\n", encoding="utf-8")
    (task_dir / "instruction.md").write_text("do it\n", encoding="utf-8")
    (task_dir / "tests").mkdir()
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8")
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_seta_env.py",
            "--tasks-root", str(tmp_path / "tasks"),
            "--output", str(out_json),
            "--harness-id", "shell",
            "--strip-prior-thinking",
            "--max-total-tokens", "0",
        ],
    )
    mod.main()
    cfg = json.loads(out_json.read_text(encoding="utf-8"))
    summary = json.loads(out_json.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert cfg["agent"]["harness"]["strip_prior_thinking"] is True
    assert "max_total_tokens" not in cfg["agent"]
    assert summary["strip_prior_thinking"] is True
    assert summary["max_total_tokens"] is None

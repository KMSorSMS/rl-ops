#!/usr/bin/env python3
"""Build a deterministic, audited verifiers-agentenv config for full SETA-Env.

Scans official CAMEL-AI SETA-Env directories (SETA_Synth + SETA_Evolve), keeps only
valid top-level Harbor task directories (<dataset>/<task>/task.toml), excludes
AppleDouble junk, nested test fixtures, GPU tasks (gpus > 0), and optionally
Docker Compose tasks (unsupported on Docker-less K8s CPU pods), then writes a
reproducible JSON config plus an audit summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shlex
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any


_POSIX_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SET_HISTORY_RE = re.compile(r"(?:^|[;&|]\s*)set\s+[+-]H(?:\s|$|[;&|#])")
_COPY_PROFILE_RE = re.compile(
    r"^\s*COPY\s+(?:--\S+\s+)*(\S+)\s+(/etc/profile(?:\.d/\S*)?)\s*$",
    re.MULTILINE,
)
_HEREDOC_PROFILE_RES = (
    re.compile(
        r"cat\s*>{1,2}\s*(/etc/profile(?:\.d/\S+)?)\s*<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?\n(.*?)\n\s*\2\b",
        re.DOTALL,
    ),
    re.compile(
        r"cat\s*<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*>{1,2}\s*(/etc/profile(?:\.d/\S+)?)\n(.*?)\n\s*\1\b",
        re.DOTALL,
    ),
)
_INLINE_PROFILE_LINE_RE = re.compile(
    r"""(?:echo(?:\s+-[enE]+)*|printf(?:\s+(?:'[^']*'|"[^"]*"))?)\s+(?:'([^']*)'|"([^"]*)")\s*>{1,2}\s*(/etc/profile(?:\.d/\S+)?)"""
)


def _split_export_tokens(line: str) -> list[str] | None:
    """Return shell tokens of the leading `export` command up to unquoted `;|&#`."""
    lex = shlex.shlex(line, posix=True, punctuation_chars=";|&")
    lex.whitespace_split = True
    lex.commenters = "#"
    tokens: list[str] = []
    try:
        for tok in lex:
            if tok in (";", "|", "&", "&&", "||"):
                break
            tokens.append(tok)
    except ValueError:
        return None
    return tokens


def _check_profile_script(content: str, label: str) -> str | None:
    """Return a failure reason if a /etc/profile* script breaks dash login shells.

    AgentENV's snapshot builder runs a `/bin/sh` (`dash`) login-shell envd probe;
    images that intentionally ship syntax-broken, PATH-wiping, or bash-only
    (`set +H`) `/etc/profile*` puzzles cannot be converted into microVM templates.
    """
    res = subprocess.run(
        ["sh", "-n"], input=content, text=True, capture_output=True, check=False
    )
    if res.returncode != 0:
        err = (res.stderr or "").strip().splitlines()[0] if res.stderr else "syntax error"
        return f"{label}: {err}"
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if _SET_HISTORY_RE.search(line):
            return f"{label}: dash-incompatible history flag ({line})"
        if re.match(r"^export(?:\s|$)", line):
            tokens = _split_export_tokens(line)
            if tokens is None:
                return f"{label}: unclosed quote in export ({line})"
            for arg in tokens[1:]:
                if arg in ("-p", "--"):
                    continue
                name, has_eq, val = arg.partition("=")
                if not _POSIX_IDENT_RE.match(name):
                    return f"{label}: invalid export identifier {arg!r} ({line})"
                if has_eq and name == "PATH" and "$PATH" not in val and "${PATH" not in val:
                    return f"{label}: overwrites PATH without preserving $PATH ({line})"
    return None


def _detect_broken_login_profile(task_dir: Path) -> str | None:
    dockerfile = task_dir / "environment" / "Dockerfile"
    if not dockerfile.is_file():
        return None
    txt = dockerfile.read_text(encoding="utf-8", errors="replace")
    if "/etc/profile" not in txt:
        return None

    env_dir = dockerfile.parent
    for match in _COPY_PROFILE_RE.finditer(txt):
        src_file = env_dir / match.group(1)
        if src_file.is_file():
            reason = _check_profile_script(
                src_file.read_text(encoding="utf-8", errors="replace"),
                f"COPY {match.group(1)} -> {match.group(2)}",
            )
            if reason:
                return reason

    for pat_idx, pat in enumerate(_HEREDOC_PROFILE_RES):
        for match in pat.finditer(txt):
            dest = match.group(1) if pat_idx == 0 else match.group(2)
            body = match.group(3)
            reason = _check_profile_script(body, f"heredoc {dest}")
            if reason:
                return reason

    inline_by_file: dict[str, list[str]] = {}
    for match in _INLINE_PROFILE_LINE_RE.finditer(txt):
        payload = match.group(1) if match.group(1) is not None else match.group(2)
        payload = payload.replace("\\n", "\n")
        inline_by_file.setdefault(match.group(3), []).append(payload)
    for dest, chunks in inline_by_file.items():
        reason = _check_profile_script("\n".join(chunks), f"inline {dest}")
        if reason:
            return reason

    return None

def discover_tasks(
    root: Path,
    *,
    datasets: tuple[str, ...],
    exclude_gpu: bool = True,
    exclude_compose: bool = True,
    exclude_broken_login_profile: bool = True,
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    selected: list[str] = []
    by_dataset: dict[str, int] = {}
    task_to_dataset: dict[str, str] = {}
    excluded_gpu: list[str] = []
    excluded_compose: list[str] = []
    excluded_broken_login_profile: list[dict[str, str]] = []
    parse_errors: list[dict[str, str]] = []
    seen: set[str] = set()
    duplicates: list[str] = []

    for ds in datasets:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Expected SETA dataset directory not found: {ds_dir}")
        ds_count = 0
        for task_dir in sorted(ds_dir.iterdir()):
            name = task_dir.name
            if not task_dir.is_dir() or name.startswith("."):
                continue
            toml_path = task_dir / "task.toml"
            if not toml_path.is_file():
                continue
            try:
                meta = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            except Exception as exc:
                parse_errors.append({"task": f"{ds}/{name}", "error": f"{type(exc).__name__}: {exc}"})
                continue

            env_cfg = meta.get("environment") or {}
            if exclude_gpu and (env_cfg.get("gpus") or 0) > 0:
                excluded_gpu.append(name)
                continue

            is_compose = (task_dir / "environment" / "docker-compose.yaml").is_file() or (
                task_dir / "tests" / "docker-compose.yaml"
            ).is_file()
            if exclude_compose and is_compose:
                excluded_compose.append(name)
                continue

            if exclude_broken_login_profile:
                profile_err = _detect_broken_login_profile(task_dir)
                if profile_err is not None:
                    excluded_broken_login_profile.append({"task": name, "reason": profile_err})
                    continue

            if name in seen:
                duplicates.append(name)
                continue
            seen.add(name)
            selected.append(name)
            task_to_dataset[name] = ds
            ds_count += 1
        by_dataset[ds] = ds_count

    selected.sort()
    digest = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    return {
        "tasks": selected,
        "by_dataset": by_dataset,
        "task_to_dataset": task_to_dataset,
        "excluded_gpu": sorted(excluded_gpu),
        "excluded_compose": sorted(excluded_compose),
        "excluded_broken_login_profile": sorted(
            excluded_broken_login_profile, key=lambda item: item["task"]
        ),
        "duplicates": sorted(duplicates),
        "parse_errors": parse_errors,
        "tasks_sha256": digest,
    }


def parse_id_rewrites(specs: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Parse ``OLD_PREFIX=NEW_PREFIX`` rewrite specs (sorted longest-prefix-first)."""
    rewrites: list[tuple[str, str]] = []
    seen_src: set[str] = set()
    for spec in specs:
        src, sep, dst = spec.partition("=")
        if not sep or not src:
            raise ValueError(
                f"Invalid --filter-csv-id-rewrite {spec!r}; expected 'OLD_PREFIX=NEW_PREFIX'"
            )
        if src in seen_src:
            raise ValueError(f"Duplicate --filter-csv-id-rewrite prefix: {src!r}")
        seen_src.add(src)
        rewrites.append((src, dst))
    rewrites.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(rewrites)


def _rewrite_task_id(task_id: str, id_rewrites: Sequence[tuple[str, str]]) -> str:
    for src, dst in id_rewrites:
        if task_id.startswith(src):
            return dst + task_id[len(src) :]
    return task_id


def _load_eval_csv_rewards(
    csv_paths: Sequence[Path],
    *,
    id_rewrites: Sequence[tuple[str, str]] = (),
) -> dict[str, list[float]]:
    """Load wide-format ``evaluated_tasks.csv`` (``task_id, traj_0, ...``).

    Follows CAMEL-AI SETA ``seta_env/dataset/filter_tasks.py``: passing multiple
    CSVs unions trajectory lists for the same task across files, while rejecting
    duplicate rows inside a single CSV and distinct raw task IDs that collide on
    the same rewritten ID.
    """
    rewards: dict[str, list[float]] = {}
    canonical_raw: dict[str, str] = {}
    for csv_path in csv_paths:
        seen_in_file: set[str] = set()
        with csv_path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or []
            traj_cols = [c for c in fields if c.startswith("traj_")]
            if "task_id" not in fields or not traj_cols:
                raise ValueError(
                    f"{csv_path} must have a 'task_id' column and >=1 'traj_*' column; got {fields}"
                )
            for row in reader:
                raw_tid = (row.get("task_id") or "").strip()
                if not raw_tid:
                    continue
                tid = _rewrite_task_id(raw_tid, id_rewrites)
                prev_raw = canonical_raw.get(tid)
                if prev_raw is not None and prev_raw != raw_tid:
                    raise ValueError(
                        f"CSV task ID collision after rewrite: {prev_raw!r} and {raw_tid!r} both map to {tid!r}"
                    )
                if tid in seen_in_file:
                    raise ValueError(f"Duplicate task_id {tid!r} (raw {raw_tid!r}) in {csv_path}")
                canonical_raw[tid] = raw_tid
                seen_in_file.add(tid)

                vals: list[float] = []
                for col in traj_cols:
                    cell = (row.get(col) or "").strip()
                    if not cell:
                        continue
                    try:
                        val = float(cell)
                    except ValueError as exc:
                        raise ValueError(
                            f"Non-numeric reward {cell!r} for {raw_tid!r} in {csv_path}"
                        ) from exc
                    if not math.isfinite(val):
                        raise ValueError(
                            f"Non-finite reward {cell!r} for {raw_tid!r} in {csv_path}"
                        )
                    vals.append(val)
                rewards.setdefault(tid, []).extend(vals)
    return rewards


def _with_selected_tasks(
    report: dict[str, Any],
    kept: list[str],
    *,
    meta_key: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    updated = dict(report)
    updated["tasks"] = kept
    if "by_dataset" in report:
        task_to_dataset = report.get("task_to_dataset")
        if not task_to_dataset:
            raise ValueError("report with 'by_dataset' must include 'task_to_dataset' for accurate filtering")
        by_dataset: dict[str, int] = {ds: 0 for ds in report["by_dataset"]}
        for tid in kept:
            ds = task_to_dataset[tid]
            by_dataset[ds] = by_dataset.get(ds, 0) + 1
        updated["by_dataset"] = by_dataset
    updated["tasks_sha256"] = hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()
    updated[meta_key] = meta
    return updated


def filter_tasks_by_eval_csv(
    report: dict[str, Any],
    csv_paths: Sequence[Path],
    *,
    drop_missing: bool = False,
    drop_too_hard: bool = False,
    drop_too_easy: bool = False,
    id_rewrites: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Filter discovered tasks using CAMEL-AI SETA Step-3 evaluation CSV rules.

    Matches ``seta_env.dataset.filter_tasks`` (with ``<= 0.0`` / ``>= 1.0``
    thresholds so shaped/penalized CSVs remain consistent with ``[0, 1]`` pass ratios):
      - ``drop_missing``: drop tasks absent from (or blank in) the CSV(s)
      - ``drop_too_hard``: drop tasks with ``max(rewards) <= 0.0``
      - ``drop_too_easy``: drop tasks with ``min(rewards) >= 1.0``
    """
    if not csv_paths:
        raise ValueError("filter_tasks_by_eval_csv requires at least one CSV path")
    if not (drop_missing or drop_too_hard or drop_too_easy):
        raise ValueError(
            "filter_tasks_by_eval_csv requires at least one of drop_missing, drop_too_hard, or drop_too_easy"
        )
    rewards = _load_eval_csv_rewards(csv_paths, id_rewrites=id_rewrites)
    discovered_set = set(report["tasks"])
    csv_unmatched = sum(1 for tid in rewards if tid not in discovered_set)

    kept: list[str] = []
    n_missing = 0
    n_hard = 0
    n_easy = 0
    for tid in report["tasks"]:
        vals = rewards.get(tid)
        if not vals:
            if drop_missing:
                n_missing += 1
                continue
            kept.append(tid)
            continue
        if drop_too_hard and max(vals) <= 0.0:
            n_hard += 1
            continue
        if drop_too_easy and min(vals) >= 1.0:
            n_easy += 1
            continue
        kept.append(tid)

    if not kept:
        raise RuntimeError(
            f"Evaluation CSV filter left 0 tasks (input={len(report['tasks'])}, "
            f"missing={n_missing}, too_hard={n_hard}, too_easy={n_easy})"
        )

    return _with_selected_tasks(
        report,
        kept,
        meta_key="eval_filter",
        meta={
            "csv_paths": [str(cp.resolve()) for cp in csv_paths],
            "drop_missing": drop_missing,
            "drop_too_hard": drop_too_hard,
            "drop_too_easy": drop_too_easy,
            "id_rewrites": [f"{src}={dst}" for src, dst in id_rewrites],
            "input_tasks": len(report["tasks"]),
            "csv_unique_tasks": len(rewards),
            "csv_unmatched_tasks": csv_unmatched,
            "kept_tasks": len(kept),
            "dropped_missing": n_missing,
            "dropped_too_hard": n_hard,
            "dropped_too_easy": n_easy,
        },
    )


def parse_dataset_caps(specs: Sequence[str]) -> dict[str, int]:
    """Parse repeatable ``DATASET=COUNT`` sampling caps."""
    caps: dict[str, int] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --max-per-dataset {spec!r}; expected 'DATASET=COUNT'")
        ds, raw_n = spec.split("=", 1)
        ds = ds.strip()
        if not ds:
            raise ValueError(f"Empty dataset name in --max-per-dataset {spec!r}")
        if ds in caps:
            raise ValueError(f"Duplicate --max-per-dataset entry for {ds!r}")
        try:
            n = int(raw_n)
        except ValueError as exc:
            raise ValueError(f"Non-integer count in --max-per-dataset {spec!r}") from exc
        if n <= 0:
            raise ValueError(f"--max-per-dataset count must be > 0, got {spec!r}")
        caps[ds] = n
    return caps


def filter_tasks_by_allowlist(
    report: dict[str, Any],
    allowlist_paths: Sequence[Path],
) -> dict[str, Any]:
    """Keep only tasks listed in one or more one-ID-per-line allowlist files."""
    if not allowlist_paths:
        raise ValueError("filter_tasks_by_allowlist requires at least one file")
    allowed: set[str] = set()
    for path in allowlist_paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            tid = line.strip()
            if tid and not tid.startswith("#"):
                allowed.add(tid)
    discovered_set = set(report["tasks"])
    kept = [tid for tid in report["tasks"] if tid in allowed]
    if not kept:
        raise RuntimeError(
            f"Task allowlist left 0 tasks (input={len(report['tasks'])}, allowlist={len(allowed)})"
        )
    return _with_selected_tasks(
        report,
        kept,
        meta_key="task_filter",
        meta={
            "files": [str(p.resolve()) for p in allowlist_paths],
            "allowlist_unique": len(allowed),
            "allowlist_unmatched": len(allowed - discovered_set),
            "input_tasks": len(report["tasks"]),
            "kept_tasks": len(kept),
        },
    )


def sample_tasks_per_dataset(
    report: dict[str, Any],
    caps: dict[str, int],
    *,
    seed: int,
) -> dict[str, Any]:
    """Deterministically subsample at most ``caps[dataset]`` tasks per dataset."""
    if not caps:
        return report
    bad_caps = {ds: c for ds, c in caps.items() if c <= 0}
    if bad_caps:
        raise ValueError(f"Dataset sampling caps must be > 0, got {bad_caps}")
    task_to_dataset = report.get("task_to_dataset")
    if not task_to_dataset:
        raise ValueError("sample_tasks_per_dataset requires 'task_to_dataset' in report")
    known_datasets = set(report.get("by_dataset", ())) | set(task_to_dataset.values())
    unknown = sorted(set(caps) - known_datasets)
    if unknown:
        raise ValueError(f"Unknown dataset(s) in --max-per-dataset: {unknown} (known: {sorted(known_datasets)})")

    by_ds_tasks: dict[str, list[str]] = {}
    for tid in report["tasks"]:
        by_ds_tasks.setdefault(task_to_dataset[tid], []).append(tid)

    rng = random.Random(seed)
    selected: set[str] = set()
    for ds in sorted(by_ds_tasks):
        pool = by_ds_tasks[ds]
        cap = caps.get(ds)
        if cap is not None and len(pool) > cap:
            selected.update(rng.sample(pool, cap))
        else:
            selected.update(pool)

    kept = [tid for tid in report["tasks"] if tid in selected]
    if not kept:
        raise RuntimeError(f"Dataset sampling left 0 tasks (input={len(report['tasks'])}, caps={caps})")
    return _with_selected_tasks(
        report,
        kept,
        meta_key="sampling",
        meta={
            "seed": seed,
            "caps": dict(sorted(caps.items())),
            "input_tasks": len(report["tasks"]),
            "kept_tasks": len(kept),
        },
    )


def build_vf_env_config(
    *,
    local_tasks_dir: str,
    tasks: list[str],
    aenv_path: str,
    api_url: str,
    tunnel_url: str,
    tunnel_port: int,
    max_turns: int,
    context_limit: int,
    summarize_threshold: int,
    build_timeout: int = 900,
    setup_timeout: float | None = 1800.0,
    rollout_timeout: float | None = 900.0,
    scoring_timeout: float | None = 600.0,
    episode_timeout: float | None = 3600.0,
    apt_mirror_root: str = "http://mirrors.huaweicloud.com",
    pypi_index_url: str = "https://mirrors.huaweicloud.com/repository/pypi/simple",
    stream_idle_timeout: int = 150,
    max_command_duration: float | None = 10.0,
    harness_id: str = "terminus-2",
    system_prompt_file: Path | None = None,
    reward_mode: str = "binary",
    full_pass_bonus: float = 0.0,
    max_total_tokens: int | None = None,
    command_timeout: float = 20.0,
    max_wait_seconds: float = 10.0,
    max_output_chars: int = 8000,
    max_parallel_tool_calls: int = 0,
    parallel_penalty: bool = False,
    strip_prior_thinking: bool = False,
) -> dict[str, Any]:
    taskset_cfg: dict[str, Any] = {
        "tasks": tasks,
        "local_tasks_dir": local_tasks_dir,
    }
    if system_prompt_file is not None:
        taskset_cfg["system_prompt"] = str(system_prompt_file.resolve(strict=True))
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
    if reward_mode == "binary" and full_pass_bonus != 0.0:
        raise ValueError("full_pass_bonus requires reward_mode='pass_ratio'")
    task_cfg: dict[str, Any] = {}
    if reward_mode != "binary":
        task_cfg["reward_mode"] = reward_mode
        task_cfg["full_pass_bonus"] = float(full_pass_bonus)
    if parallel_penalty or max_parallel_tool_calls > 0:
        rewards_py = str((Path(__file__).resolve().parent / "rewards.py").resolve(strict=True))
        task_cfg.setdefault("metrics", {})["max_parallel_tool_calls"] = {
            "fn": f"{rewards_py}:max_parallel_tool_calls",
        }
        if parallel_penalty:
            task_cfg.setdefault("rewards", {})["parallel_tool_call_penalty"] = {
                "fn": f"{rewards_py}:parallel_tool_call_penalty",
                "weight": 1.0,
            }
    if task_cfg:
        taskset_cfg["task"] = task_cfg

    if harness_id == "shell":
        harness_cfg: dict[str, Any] = {
            "id": "shell",
            "command_timeout": float(command_timeout),
            "max_wait_seconds": float(max_wait_seconds),
            "max_output_chars": int(max_output_chars),
            **({"max_parallel_tool_calls": int(max_parallel_tool_calls)} if max_parallel_tool_calls > 0 else {}),
            **({"strip_prior_thinking": True} if strip_prior_thinking else {}),
        }
        interception_cfg: dict[str, Any] = {"type": "server"}
    elif harness_id == "terminus-2":
        harness_cfg = {
            "id": "terminus-2",
            "env": {
                "UV_INDEX_URL": pypi_index_url,
                "UV_HTTP_TIMEOUT": "120",
                "UV_PYTHON_INSTALL_MIRROR": "https://registry.npmmirror.com/-/binary/python-build-standalone",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "VF_CONTEXT_LIMIT": str(context_limit),
                "VF_SUMMARIZE_THRESHOLD": str(summarize_threshold),
                **(
                    {"VF_MAX_COMMAND_DURATION": f"{max_command_duration:g}"}
                    if max_command_duration is not None and max_command_duration > 0
                    else {}
                ),
            },
        }
        interception_cfg = {
            "type": "server",
            "tunnel": {
                "type": "custom",
                "url": tunnel_url,
                "port": tunnel_port,
            },
        }
    else:
        raise ValueError(f"Unsupported harness_id: {harness_id!r} (expected 'shell' or 'terminus-2')")

    cfg: dict[str, Any] = {
        "taskset": taskset_cfg,
        "agent": {
            "max_turns": max_turns,
            **({"max_total_tokens": int(max_total_tokens)} if max_total_tokens is not None and max_total_tokens > 0 else {}),
            "runtime": {
                "type": "custom",
                "import_path": "verifiers_agentenv.runtime.AgentENVBackend",
                "api_url": api_url,
                "aenv": aenv_path,
                "terminal_only": True,
                "ubuntu_apt_mirror": f"{apt_mirror_root.rstrip('/')}/ubuntu",
                "ubuntu_image": "public.ecr.aws/docker/library/ubuntu@sha256:9a04f13b3f80ef056361e30868593b1cfd2279fe19e4081cb93a90bf56819d6a",
                "image_prefix_rewrites": {"rocker/": "mirror.gcr.io/rocker/"},
                "build_url_rewrites": {
                    "https://cloud.r-project.org": "https://mirrors.tuna.tsinghua.edu.cn/CRAN",
                    "https://cran.r-project.org": "https://mirrors.tuna.tsinghua.edu.cn/CRAN",
                    "https://registry.npmjs.org": "https://registry.npmmirror.com",
                },
                "env": {
                    "APT_MIRROR_ROOT": apt_mirror_root.rstrip("/"),
                    "PIP_INDEX_URL": pypi_index_url,
                    "UV_INDEX_URL": pypi_index_url,
                    "UV_PYTHON_INSTALL_MIRROR": "https://registry.npmmirror.com/-/binary/python-build-standalone",
                    "UV_INSTALLER_GITHUB_BASE_URL": "https://gh-proxy.org/https://github.com",
                    "RUSTUP_DIST_SERVER": "https://mirrors.ustc.edu.cn/rust-static",
                    "RUSTUP_UPDATE_ROOT": "https://mirrors.ustc.edu.cn/rust-static/rustup",
                    "npm_config_registry": "https://registry.npmmirror.com",
                    "GOPROXY": "https://goproxy.cn,direct",
                },
                "build_timeout": int(build_timeout),
                "sandbox_timeout": max(1800, int(episode_timeout or 2400)),
                "stream_idle_timeout": int(stream_idle_timeout),
                "max_sandbox_lifetime": 7200,
                "lease_warn_interval": 1800,
            },
            "harness": harness_cfg,
        },
        "interception": interception_cfg,
    }
    agent_timeout: dict[str, float] = {}
    if setup_timeout is not None and setup_timeout > 0:
        agent_timeout["setup"] = float(setup_timeout)
    if rollout_timeout is not None and rollout_timeout > 0:
        agent_timeout["rollout"] = float(rollout_timeout)
    if scoring_timeout is not None and scoring_timeout > 0:
        agent_timeout["scoring"] = float(scoring_timeout)
    if agent_timeout:
        cfg["agent"]["timeout"] = agent_timeout
    if episode_timeout is not None and episode_timeout > 0:
        cfg["timeout"] = {"episode": float(episode_timeout)}
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build audited SETA-Env verifiers-agentenv config.")
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path("/models/datasets/seta-env-release"),
        help="Root directory containing SETA_Synth and SETA_Evolve.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["SETA_Synth", "SETA_Evolve"],
        help="Dataset subdirectories under --tasks-root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON path for vf_env_args.",
    )
    parser.add_argument(
        "--aenv",
        default="/mnt/devpod-home/yzwliam/rl-prj/tools/agentenv/aenv",
        help="Absolute path to AgentENV CLI binary.",
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:28300")
    parser.add_argument("--tunnel-url", default="http://192.168.200.15:28303")
    parser.add_argument("--tunnel-port", type=int, default=28301)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument(
        "--build-timeout",
        type=int,
        default=900,
        help="Per-template AgentENV cold-build timeout in seconds (kept < --setup-timeout so queued tasks wait cleanly behind the build semaphore).",
    )
    parser.add_argument(
        "--setup-timeout",
        type=float,
        default=1800.0,
        help="Per-rollout setup/provisioning timeout in seconds (0 disables; default 1800s >= 2x --build-timeout).",
    )
    parser.add_argument(
        "--rollout-timeout",
        type=float,
        default=900.0,
        help="Per-rollout agent solve timeout in seconds (0 disables; default 900s matches SETA paper; cleanly stops & scores trace).",
    )
    parser.add_argument(
        "--scoring-timeout",
        type=float,
        default=600.0,
        help="Per-rollout verifier scoring timeout in seconds (0 disables; default 600s matches SETA paper).",
    )
    parser.add_argument(
        "--episode-timeout",
        type=float,
        default=3600.0,
        help="Outer per-episode backstop timeout in seconds (0 disables; default 3600s > setup+rollout+scoring so stage timeouts trigger cleanly).",
    )
    parser.add_argument(
        "--context-limit",
        type=int,
        default=123072,
        help="Terminus-2 context limit (default 131072 - 8000 margin matching official SETA).",
    )
    parser.add_argument(
        "--summarize-threshold",
        type=int,
        default=0,
        help="Terminus-2 proactive_summarization_threshold (FREE tokens headroom; 0 disables proactive summarization within context_limit to match official SETA).",
    )
    parser.add_argument("--apt-mirror-root", default="http://mirrors.huaweicloud.com")
    parser.add_argument("--pypi-index-url", default="https://mirrors.huaweicloud.com/repository/pypi/simple")
    parser.add_argument("--stream-idle-timeout", type=int, default=150)
    parser.add_argument("--max-command-duration", type=float, default=10.0, help="Cap per-command unconditional tmux sleep in seconds (0 disables; default 10s).")
    parser.add_argument("--harness-id", choices=("terminus-2", "shell"), default="terminus-2")
    parser.add_argument("--system-prompt-file", type=Path, default=None, help="Path to system prompt file passed via taskset.system_prompt.")
    parser.add_argument("--reward-mode", choices=("binary", "pass_ratio"), default="binary")
    parser.add_argument("--full-pass-bonus", type=float, default=0.0)
    parser.add_argument("--max-total-tokens", type=int, default=0, help="Native AgentConfig.max_total_tokens cap (0 disables).")
    parser.add_argument("--command-timeout", type=float, default=20.0, help="ShellHarness blocking shell_exec timeout in seconds.")
    parser.add_argument("--max-wait-seconds", type=float, default=10.0, help="ShellHarness max wait cap for shell_wait in seconds.")
    parser.add_argument("--max-output-chars", type=int, default=8000, help="ShellHarness head+tail output truncation limit.")
    parser.add_argument("--max-parallel-tool-calls", type=int, default=0, help="ShellHarness max parallel tool calls per turn (0 = unlimited).")
    parser.add_argument(
        "--strip-prior-thinking",
        action="store_true",
        help="Strip prior assistant <think> blocks and reasoning fields from shell harness history.",
    )
    parser.add_argument(
        "--parallel-penalty",
        action="store_true",
        help="Plug official SETA parallel_limit soft penalty (-min(max(0, max_parallel - 5) * 0.05, 0.2)) via verifiers TaskConfig.rewards.",
    )
    parser.add_argument(
        "--filter-csv",
        action="append",
        type=Path,
        default=[],
        help="Optional evaluated_tasks.csv (task_id, traj_*) for official Step-3 task filtering (repeatable).",
    )
    parser.add_argument("--drop-missing", action="store_true", help="Drop tasks absent from (or blank in) --filter-csv.")
    parser.add_argument("--drop-too-hard", action="store_true", help="Drop tasks with max(reward) <= 0.0 in --filter-csv.")
    parser.add_argument("--drop-too-easy", action="store_true", help="Drop tasks with min(reward) >= 1.0 in --filter-csv.")
    parser.add_argument(
        "--filter-csv-id-rewrite",
        action="append",
        default=[],
        help="Optional OLD_PREFIX=NEW_PREFIX rewrite applied to CSV task_id values before matching (repeatable).",
    )
    parser.add_argument(
        "--task-filter",
        type=Path,
        action="append",
        default=[],
        help="Optional allowlist file (one task_id per line, # comments ignored; repeatable).",
    )
    parser.add_argument(
        "--max-per-dataset",
        action="append",
        default=[],
        metavar="DATASET=COUNT",
        help="Deterministically subsample at most COUNT tasks from DATASET (repeatable).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=1,
        help="Random seed for --max-per-dataset subsampling (default: 1).",
    )
    parser.add_argument("--include-gpu", action="store_true")
    parser.add_argument("--include-compose", action="store_true")
    parser.add_argument("--include-broken-login-profile", action="store_true")
    parser.add_argument(
        "--validate-harbor",
        action="store_true",
        help="Run verifiers-agentenv's actual taskset loader to verify every selected task.",
    )
    args = parser.parse_args()

    has_filter_flag = any(
        (args.drop_missing, args.drop_too_hard, args.drop_too_easy, bool(args.filter_csv_id_rewrite))
    )
    if has_filter_flag and not args.filter_csv:
        parser.error("--drop-missing/--drop-too-hard/--drop-too-easy/--filter-csv-id-rewrite require --filter-csv")
    if args.filter_csv and not (args.drop_missing or args.drop_too_hard or args.drop_too_easy):
        parser.error("--filter-csv requires at least one of --drop-missing, --drop-too-hard, or --drop-too-easy")
    id_rewrites = parse_id_rewrites(args.filter_csv_id_rewrite)
    dataset_caps = parse_dataset_caps(args.max_per_dataset)

    report = discover_tasks(
        args.tasks_root,
        datasets=tuple(args.datasets),
        exclude_gpu=not args.include_gpu,
        exclude_compose=not args.include_compose,
        exclude_broken_login_profile=not args.include_broken_login_profile,
    )
    if args.filter_csv:
        report = filter_tasks_by_eval_csv(
            report,
            args.filter_csv,
            drop_missing=args.drop_missing,
            drop_too_hard=args.drop_too_hard,
            drop_too_easy=args.drop_too_easy,
            id_rewrites=id_rewrites,
        )
    if args.task_filter:
        report = filter_tasks_by_allowlist(report, args.task_filter)
    if dataset_caps:
        report = sample_tasks_per_dataset(
            report,
            dataset_caps,
            seed=args.sample_seed,
        )
    if args.max_total_tokens < 0:
        raise ValueError(f"--max-total-tokens must be >= 0, got {args.max_total_tokens}")
    cfg = build_vf_env_config(
        local_tasks_dir=str(args.tasks_root.resolve()),
        tasks=report["tasks"],
        aenv_path=args.aenv,
        api_url=args.api_url,
        tunnel_url=args.tunnel_url,
        tunnel_port=args.tunnel_port,
        max_turns=args.max_turns,
        context_limit=args.context_limit,
        summarize_threshold=args.summarize_threshold,
        build_timeout=args.build_timeout,
        setup_timeout=args.setup_timeout if args.setup_timeout > 0 else None,
        rollout_timeout=args.rollout_timeout if args.rollout_timeout > 0 else None,
        scoring_timeout=args.scoring_timeout if args.scoring_timeout > 0 else None,
        episode_timeout=args.episode_timeout if args.episode_timeout > 0 else None,
        apt_mirror_root=args.apt_mirror_root,
        pypi_index_url=args.pypi_index_url,
        stream_idle_timeout=args.stream_idle_timeout,
        max_command_duration=args.max_command_duration if args.max_command_duration > 0 else None,
        harness_id=args.harness_id,
        system_prompt_file=args.system_prompt_file,
        reward_mode=args.reward_mode,
        full_pass_bonus=args.full_pass_bonus,
        max_total_tokens=args.max_total_tokens if args.max_total_tokens > 0 else None,
        command_timeout=args.command_timeout,
        max_wait_seconds=args.max_wait_seconds,
        max_output_chars=args.max_output_chars,
        max_parallel_tool_calls=args.max_parallel_tool_calls,
        parallel_penalty=args.parallel_penalty,
        strip_prior_thinking=args.strip_prior_thinking,
    )

    if args.validate_harbor:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import load_vf_env

        env = load_vf_env("verifiers-agentenv", cfg)
        loaded = list(env.taskset.load())
        if len(loaded) != len(report["tasks"]):
            raise RuntimeError(
                f"Taskset count mismatch: expected {len(report['tasks'])}, loaded {len(loaded)}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    summary_path = args.output.with_suffix(".summary.json")
    summary = {
        "tasks_root": str(args.tasks_root.resolve()),
        "total_selected": len(report["tasks"]),
        "by_dataset": report["by_dataset"],
        "excluded_gpu_count": len(report["excluded_gpu"]),
        "excluded_gpu": report["excluded_gpu"],
        "excluded_compose_count": len(report["excluded_compose"]),
        "excluded_compose": report["excluded_compose"],
        "excluded_broken_login_profile_count": len(report["excluded_broken_login_profile"]),
        "excluded_broken_login_profile": report["excluded_broken_login_profile"],
        "duplicates": report["duplicates"],
        "parse_errors": report["parse_errors"],
        "tasks_sha256": report["tasks_sha256"],
        "max_turns": args.max_turns,
        "build_timeout": args.build_timeout,
        "setup_timeout": args.setup_timeout,
        "episode_timeout": args.episode_timeout,
        "harness_id": args.harness_id,
        "reward_mode": args.reward_mode,
        "full_pass_bonus": args.full_pass_bonus,
        "max_parallel_tool_calls": args.max_parallel_tool_calls,
        "parallel_penalty": args.parallel_penalty,
        "strip_prior_thinking": args.strip_prior_thinking,
        "max_total_tokens": args.max_total_tokens if args.max_total_tokens > 0 else None,
        "system_prompt_file": str(args.system_prompt_file.resolve()) if args.system_prompt_file else None,
        "context_limit": args.context_limit,
        "summarize_threshold": args.summarize_threshold,
        **({"eval_filter": report["eval_filter"]} if "eval_filter" in report else {}),
        **({"task_filter": report["task_filter"]} if "task_filter" in report else {}),
        **({"sampling": report["sampling"]} if "sampling" in report else {}),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("excluded_gpu", "excluded_compose")}, indent=2))


if __name__ == "__main__":
    main()

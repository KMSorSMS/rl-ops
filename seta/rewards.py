"""Plugged verifiers reward/metric hooks for SETA-Env RL recipes.

Loaded via `TaskConfig.rewards` / `TaskConfig.metrics` (`path/to/rewards.py:fn`),
matching `camel-ai/seta` `seta_env/verifiers/reward_fn.py` without leaking
recipe-specific shaping into the `verifiers` library.
"""

from __future__ import annotations

from verifiers.v1.trace import Trace

PARALLEL_THRESHOLD = 5
PENALTY_PER_EXCESS = 0.05
MAX_PARALLEL_PENALTY = 0.2


def _max_parallel_tool_calls(trace: Trace) -> int:
    return max(
        (len(msg.tool_calls) for msg in trace.assistant_messages if msg.tool_calls),
        default=0,
    )


async def max_parallel_tool_calls(trace: Trace) -> float:
    """Peak number of tool calls requested by the model in any single sampled turn."""
    return float(_max_parallel_tool_calls(trace))


async def parallel_tool_call_penalty(trace: Trace) -> float:
    """Official SETA `pass_ratio_parallel_penalty` soft penalty term.

    Formula from `camel-ai/seta/seta_env/verifiers/reward_fn.py`:
        `-min(max(0, max_parallel - 5) * 0.05, 0.2)`
    Combined additively by `verifiers` with Harbor's `pass_ratio` + `full_pass_bonus`.
    """
    excess = max(0, _max_parallel_tool_calls(trace) - PARALLEL_THRESHOLD)
    return 0.0 if excess == 0 else -min(excess * PENALTY_PER_EXCESS, MAX_PARALLEL_PENALTY)

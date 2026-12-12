"""Turn graded rollouts into offline GRPO groups."""

from __future__ import annotations

from typing import Any

# A group needs this many finished completions, and this much reward between its best and worst, to carry a signal.
MIN_COMPLETIONS = 4
MIN_REWARD_SPREAD = 0.05


def build_group(prompt: str, samples: list[dict[str, Any]], *, require_pass: bool = False) -> dict[str, Any] | None:
    """One offline GRPO row, or None when the finished samples give no usable reward spread.

    A sample cut at the token limit is left out: the chat template would close its turn, which the model never wrote.
    With `require_pass`, a group with no passing completion is dropped too: it only ranks failures against each
    other, so most of its push lowers the probability of the policy's own tokens.
    """
    finished = [s for s in samples if s["finish_reason"] == "stop"]
    rewards = [float(s["reward"]) for s in finished]
    if len(finished) < MIN_COMPLETIONS or max(rewards) - min(rewards) < MIN_REWARD_SPREAD:
        return None
    if require_pass and not any(s["pass_all"] for s in finished):
        return None
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "completions": [
            [{"role": "assistant", "content": s["content"], "reasoning_content": s["reasoning"]}] for s in finished
        ],
        "rewards": rewards,
    }


def summarize_rollouts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass rates per tier and how many prompts were all solved, all failed or mixed."""

    def tier(selected: list[dict[str, Any]]) -> dict[str, Any]:
        samples = [s for row in selected for s in row["samples"]]
        solved = [sum(s["pass_all"] for s in row["samples"]) for row in selected]
        return {
            "prompts": len(selected),
            "samples": len(samples),
            "pass_rate": round(sum(s["pass_all"] for s in samples) / max(1, len(samples)), 4),
            "mean_reward": round(sum(s["reward"] for s in samples) / max(1, len(samples)), 4),
            "truncated": sum(s["finish_reason"] != "stop" for s in samples),
            "all_solved": sum(n == len(row["samples"]) for n, row in zip(solved, selected, strict=True)),
            "none_solved": sum(n == 0 for n in solved),
        }

    return {
        "all": tier(rows),
        "sft_families": tier([r for r in rows if not r["ood_family"]]),
        "rl_only_families": tier([r for r in rows if r["ood_family"]]),
    }

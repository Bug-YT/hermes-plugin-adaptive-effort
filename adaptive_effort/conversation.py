"""Conversation-level effort carryover.

The per-message classifier looks at the current user message (plus a small
recent history).  This module combines that result with the efforts of earlier
user messages so a complex conversation does not collapse back to ``low`` on a
short follow-up.

Previous messages are scored with the fast heuristic classifier by the
middleware; that keeps each turn cheap regardless of whether the current
classifier is an embedding model.  The current message's own effort is always a
floor: carryover can only raise it, never lower it.
"""

from __future__ import annotations

from typing import Sequence

from .scoring import Score, ScoringPolicy

_TIER_VALUE = {"low": 0, "high": 1, "max": 2}
_VALUE_TIER = {value: tier for tier, value in _TIER_VALUE.items()}
_MODES = {"max", "weighted", "mean"}
_DEFAULT_DECAY = 0.75


def _minimum_score(policy: ScoringPolicy, effort: str) -> float:
    """Lowest raw score that still maps to *effort* under *policy*."""
    if effort == "max":
        return policy.high_below
    if effort == "high":
        return policy.low_below
    return float("-inf")


def _tier_for_average(value: float) -> str:
    if value < 0.75:
        return "low"
    if value < 1.25:
        return "high"
    return "max"


def _decay(decay: float) -> float:
    try:
        value = float(decay)
    except (TypeError, ValueError):
        return _DEFAULT_DECAY
    if not 0 < value <= 1:
        return _DEFAULT_DECAY
    return value


def _conversation_signals(
    current: Score,
    previous: Sequence[Score],
    final_effort: str,
    mode: str,
) -> list[str]:
    efforts = [entry.effort for entry in previous]
    if len(efforts) <= 8:
        detail = "[" + ",".join(efforts) + "]"
    else:
        counts = {tier: efforts.count(tier) for tier in _TIER_VALUE}
        detail = f"{counts} (+{len(efforts) - 8} more)"
    return [
        *current.signals,
        f"conversation: previous={len(previous)} {detail} -> {final_effort} (mode={mode})",
    ]


def combine_conversation(
    current: Score,
    previous: Sequence[Score],
    *,
    mode: str = "max",
    decay: float = _DEFAULT_DECAY,
    policy: ScoringPolicy | None = None,
) -> Score:
    """Return *current* raised by the efforts in *previous*.

    ``max`` (default) uses the highest previous effort.  ``weighted`` uses a
    recency-weighted average (most recent first); ``mean`` uses a simple
    average.  In both blended modes the average is mapped to a tier, and the
    current effort is still a floor.

    *previous* is expected oldest-first.  Scores with an unknown tier are
    ignored.  If the combination does not raise the current tier, the original
    ``Score`` object is returned unchanged.
    """

    previous = [entry for entry in previous if entry.effort in _TIER_VALUE]
    if not previous:
        return current

    policy = policy or ScoringPolicy()
    mode = mode if mode in _MODES else "max"
    current_value = _TIER_VALUE[current.effort]

    if mode == "max":
        final_value = max(_TIER_VALUE[entry.effort] for entry in previous)
        final_effort = _VALUE_TIER[final_value]
    else:
        if mode == "mean":
            values = [_TIER_VALUE[entry.effort] for entry in previous]
            average = sum(values) / len(values)
        else:
            # previous is oldest-first; reverse so the newest has weight 1.
            values = [
                _TIER_VALUE[entry.effort] for entry in reversed(previous)
            ]
            weight = _decay(decay)
            weights = [weight**index for index in range(len(values))]
            average = sum(w * value for w, value in zip(weights, values)) / sum(
                weights
            )
        final_effort = _tier_for_average(average)

    if _TIER_VALUE[final_effort] <= current_value:
        return current

    score = max(current.score, _minimum_score(policy, final_effort))
    return Score(
        score=score,
        effort=final_effort,
        signals=_conversation_signals(current, previous, final_effort, mode),
        backend=current.backend,
    )
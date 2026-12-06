"""Deterministic heuristic complexity scoring.

The scorer is intentionally dependency-free: it turns one user message (plus an
optional recent history) into a score and one of three effort tiers. It is the
fallback for every embedding backend and the default when no model is available,
so its behaviour should stay explainable from the signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .keywords import (
    CODE_SYNTAX,
    CODE_TERMS,
    COMPLEX_INDICATORS,
    MULTI_STEP_PATTERNS,
    REASONING_MARKERS,
    SIMPLE_GREETINGS,
    SIMPLE_INDICATORS,
    TECHNICAL_TERMS,
    contains,
    has_code_block,
    has_file_path,
    question_count,
)

_EFFORT_TIER_ORDER = ("low", "high", "max")


@dataclass(frozen=True)
class Score:
    """Result of scoring one message.

    Attributes:
        score: Normalized complexity score. The heuristic can produce negative
            values for simple messages; embedding backends map their cosine tier
            into a small negative-to-positive range.
        effort: ``"low"``, ``"high"`` or ``"max"``.
        signals: Human-readable reasons, useful for debugging and metrics.
        backend: Name of the backend that produced the score.
    """

    score: float
    effort: str
    signals: list[str]
    backend: str = "heuristic"

    def __post_init__(self) -> None:
        if self.effort not in _EFFORT_TIER_ORDER:
            raise ValueError(f"unknown effort tier: {self.effort!r}")


@dataclass(frozen=True)
class ScoringPolicy:
    """Thresholds used to map a raw score to an effort tier."""

    low_below: float = 0.0
    high_below: float = 0.15

    def __post_init__(self) -> None:
        if self.high_below <= self.low_below:
            raise ValueError("high_below must be greater than low_below")

    def effort_for(self, score: float) -> str:
        if score < self.low_below:
            return "low"
        if score < self.high_below:
            return "high"
        return "max"


_DEFAULT_POLICY = ScoringPolicy()


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _message_text(message: Any) -> str:
    """Extract text from a chat message dict, a plain string, or content parts."""
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    if isinstance(message, Mapping):
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, Mapping) and part.get("type") == "text"
            ]
            return " ".join(str(part) for part in parts)
    return ""


def _history_texts(history: Optional[Sequence[Any]]) -> list[str]:
    if not history:
        return []
    texts: list[str] = []
    for message in history:
        if isinstance(message, str):
            text = message.strip()
        elif isinstance(message, Mapping) and message.get("role") == "user":
            text = _message_text(message).strip()
        else:
            continue
        if text:
            texts.append(text)
    return texts


def _length_score(word_count: int, signals: list[str]) -> float:
    if word_count < 15:
        signals.append(f"short ({word_count} words)")
        return -0.05
    if word_count > 400:
        signals.append(f"very long ({word_count} words)")
        return 0.15
    if word_count > 150:
        signals.append(f"long ({word_count} words)")
        return 0.08
    return 0.0


def _code_score(text: str, lower: str, signals: list[str]) -> float:
    hits = sum(1 for term in CODE_SYNTAX if contains(lower, term))
    hits += sum(1 for term in CODE_TERMS if contains(lower, term))
    if has_code_block(text):
        hits += 3
    if has_file_path(text):
        hits += 1

    if hits >= 5:
        signals.append(f"heavy code ({hits} hits)")
        return 0.25
    if hits >= 2:
        signals.append(f"code keywords ({hits})")
        return 0.15
    if hits >= 1:
        signals.append(f"light code ({hits})")
        return 0.05
    return 0.0


def _reasoning_score(lower: str, signals: list[str]) -> float:
    hits = sum(1 for marker in REASONING_MARKERS if contains(lower, marker))
    if hits >= 3:
        signals.append(f"deep reasoning ({hits} markers)")
        return 0.30
    if hits >= 2:
        signals.append(f"reasoning markers ({hits})")
        return 0.20
    if hits >= 1:
        signals.append(f"some reasoning ({hits})")
        return 0.10
    return 0.0


def _technical_score(lower: str, signals: list[str]) -> float:
    hits = sum(1 for term in TECHNICAL_TERMS if contains(lower, term))
    if hits >= 8:
        signals.append(f"tech-heavy ({hits} terms)")
        return 0.15
    if hits >= 4:
        signals.append(f"technical ({hits} terms)")
        return 0.08
    return 0.0


def _simple_score(lower: str, word_count: int, signals: list[str]) -> float:
    first_word = lower.split()[0] if lower.split() else ""
    if first_word in SIMPLE_GREETINGS:
        signals.append(f"greeting: '{first_word}'")
        return -0.20

    hits = sum(1 for indicator in SIMPLE_INDICATORS if contains(lower, indicator))
    if hits >= 2 and word_count < 30:
        signals.append(f"simple question ({hits} indicators)")
        return -0.10
    if hits >= 1 and word_count < 20:
        signals.append(f"likely simple ({hits} indicator)")
        return -0.05
    return 0.0


def _multi_step_score(lower: str, signals: list[str]) -> float:
    hits = sum(1 for pattern in MULTI_STEP_PATTERNS if contains(lower, pattern))
    if hits >= 3:
        signals.append(f"multi-step ({hits} patterns)")
        return 0.15
    if hits >= 1:
        signals.append(f"sequential ({hits} patterns)")
        return 0.08
    return 0.0


def _complex_task_score(lower: str, signals: list[str]) -> float:
    hits = sum(1 for indicator in COMPLEX_INDICATORS if contains(lower, indicator))
    if hits >= 2:
        signals.append(f"explicit complex task ({hits})")
        return 0.30
    if hits >= 1:
        signals.append(f"task verb ({hits})")
        return 0.15
    return 0.0


def _question_score(text: str, signals: list[str]) -> float:
    questions = question_count(text)
    if questions >= 3:
        signals.append(f"multi-question ({questions})")
        return 0.10
    return 0.0


def _context_score(
    history: Optional[Sequence[Any]],
    history_turns: int,
    signals: list[str],
) -> float:
    if history_turns <= 0 or not history:
        return 0.0
    previous_users = _history_texts(history)[-history_turns:]
    if not previous_users:
        return 0.0
    for text in previous_users:
        lower = text.lower()
        if any(contains(lower, indicator) for indicator in COMPLEX_INDICATORS):
            signals.append("context: previous turn was complex")
            return 0.05
    return 0.0


def score_complexity(
    user_message: str,
    conversation_history: Optional[Sequence[Any]] = None,
    *,
    policy: ScoringPolicy = _DEFAULT_POLICY,
    history_turns: int = 3,
) -> Score:
    """Score the complexity of a user message.

    Args:
        user_message: The message to classify.
        conversation_history: Preceding messages (the current message should not
            be included). Used only for a small complexity-context boost.
        policy: Score-to-tier thresholds.
        history_turns: How many previous user turns to consider for context.
    """
    if user_message is None or not str(user_message).strip():
        return Score(score=0.0, effort="low", signals=["empty message"])

    text = str(user_message).strip()
    lower = text.lower()
    word_count = len(text.split())
    signals: list[str] = []

    score = 0.0
    score += _length_score(word_count, signals)
    score += _code_score(text, lower, signals)
    score += _reasoning_score(lower, signals)
    score += _technical_score(lower, signals)
    score += _simple_score(lower, word_count, signals)
    score += _multi_step_score(lower, signals)
    score += _complex_task_score(lower, signals)
    score += _question_score(text, signals)
    score += _context_score(conversation_history, history_turns, signals)

    score = _clamp(score)
    return Score(
        score=round(score, 4),
        effort=policy.effort_for(score),
        signals=signals or ["no strong signals"],
        backend="heuristic",
    )


def format_score_log(score: Score) -> str:
    """One-line representation for logs and metrics."""
    signals_str = ", ".join(score.signals[:5]) if score.signals else "no signals"
    return f"effort={score.effort} score={score.score:+.3f} signals=[{signals_str}]"


__all__ = [
    "Score",
    "ScoringPolicy",
    "score_complexity",
    "format_score_log",
]
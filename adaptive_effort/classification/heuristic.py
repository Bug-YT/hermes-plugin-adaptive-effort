"""Dependency-free heuristic classifier."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..scoring import Score, ScoringPolicy, score_complexity
from .base import Classifier


class HeuristicClassifier:
    """Classify with the pure-Python scorer."""

    backend = "heuristic"

    def __init__(
        self,
        policy: ScoringPolicy | None = None,
        history_turns: int = 3,
    ) -> None:
        self._policy = policy or ScoringPolicy()
        self._history_turns = max(0, int(history_turns))

    def classify(
        self,
        message: str,
        history: Optional[Sequence[Any]] = None,
    ) -> Score:
        return score_complexity(
            message,
            history,
            policy=self._policy,
            history_turns=self._history_turns,
        )
"""Classifier factory."""

from __future__ import annotations

from .base import Classifier
from .embedding import EmbeddingClassifier
from .heuristic import HeuristicClassifier
from ..config import Settings


def build_classifier(settings: Settings) -> Classifier:
    """Return the classifier selected by *settings*."""
    if settings.backend == "heuristic":
        return HeuristicClassifier(
            policy=settings.policy,
            history_turns=settings.history_turns,
        )
    return EmbeddingClassifier(settings)


__all__ = ["build_classifier"]
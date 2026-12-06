"""Public API for the adaptive-effort plugin."""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from .classification import build_classifier
from .config import Settings, load_settings
from .middleware import make_middleware
from .scoring import Score, score_complexity

logger = logging.getLogger(__name__)


def register(ctx: Any) -> None:
    """Register the ``llm_request`` middleware with Hermes."""
    settings = load_settings(ctx)
    if not settings.enabled:
        logger.info("adaptive-effort: disabled by configuration")
        return
    if not hasattr(ctx, "register_middleware"):
        logger.error(
            "adaptive-effort: this Hermes version has no plugin middleware API; "
            "adaptive effort is disabled"
        )
        return
    ctx.register_middleware("llm_request", make_middleware(settings))
    logger.info(
        "adaptive-effort: registered (backend=%s, tiers low/high/max)",
        settings.backend,
    )


def classify(
    message: str,
    history: Optional[Sequence[Any]] = None,
    settings: Optional[Settings] = None,
) -> Score:
    """Classify a message with the configured backend (lazy-loading if needed)."""
    settings = settings or load_settings()
    return build_classifier(settings).classify(message, history)


def score_message(
    message: str,
    history: Optional[Sequence[Any]] = None,
    settings: Optional[Settings] = None,
) -> Score:
    """Alias for :func:`classify` with the heuristic-friendly name."""
    return classify(message, history, settings)
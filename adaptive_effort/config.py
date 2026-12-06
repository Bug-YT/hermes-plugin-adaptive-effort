"""Plugin configuration.

Values come from the Hermes plugin settings (``plugins.entries.<id>.settings``)
and can be overridden with ``ADAPTIVE_EFFORT_*`` environment variables.  The
environment wins so tests and container images can override a deployment
without editing Hermes config.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from .scoring import ScoringPolicy

logger = logging.getLogger(__name__)

_MISSING = object()
_DEFAULT_METRICS = Path.home() / ".hermes" / "logs" / "adaptive-effort.jsonl"
_DEFAULT_MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_VALID_BACKENDS = {"auto", "bge_m3", "minilm", "heuristic"}


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    return bool(value)


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve(
    ctx: Any,
    env: Mapping[str, str],
    key: str,
    env_name: str,
    default: Any,
    coerce,
) -> Any:
    env_value = env.get(env_name, "")
    if env_value != "":
        return coerce(env_value, default)

    value = _MISSING
    if ctx is not None:
        try:
            value = ctx.get_config(key, _MISSING)
        except Exception:
            value = _MISSING
    if value is _MISSING or value is None:
        value = default
    return coerce(value, default)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the plugin."""

    enabled: bool = True
    backend: str = "auto"
    policy: ScoringPolicy = field(default_factory=ScoringPolicy)
    use_history: bool = True
    history_turns: int = 3
    conversation_effort: bool = True
    conversation_history_turns: int = 0
    conversation_history_cap: int = 100
    conversation_aggregation: str = "max"
    conversation_decay: float = 0.75
    metrics_enabled: bool = True
    log_message_content: bool = True
    metrics_path: Path = field(default_factory=lambda: _DEFAULT_METRICS)
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: float = 10.0
    bge_m3_model: str = "bge-m3"
    minilm_model: str = _DEFAULT_MINILM
    respect_explicit_reasoning: bool = True

    @property
    def low_below(self) -> float:
        return self.policy.low_below

    @property
    def high_below(self) -> float:
        return self.policy.high_below


def load_settings(ctx: Any = None, environ: Optional[Mapping[str, str]] = None) -> Settings:
    """Load settings from *ctx* (Hermes plugin settings) and *environ* (defaults to os.environ)."""
    env = os.environ if environ is None else environ

    enabled = _resolve(ctx, env, "enabled", "ADAPTIVE_EFFORT_ENABLED", True, _as_bool)

    backend = str(
        _resolve(ctx, env, "backend", "ADAPTIVE_EFFORT_BACKEND", "auto", lambda v, d: str(v).strip().lower())
    )
    if backend in {"bge-m3", "bge_m3", "ollama"}:
        backend = "bge_m3"
    if backend not in _VALID_BACKENDS:
        logger.warning("adaptive-effort: unknown backend %r, falling back to auto", backend)
        backend = "auto"

    low_below = _resolve(
        ctx, env, "low_below", "ADAPTIVE_EFFORT_LOW_BELOW", 0.0, _as_float
    )
    high_below = _resolve(
        ctx, env, "high_below", "ADAPTIVE_EFFORT_HIGH_BELOW", 0.15, _as_float
    )
    if high_below <= low_below:
        logger.warning(
            "adaptive-effort: high_below (%s) must exceed low_below (%s); using 0.15",
            high_below,
            low_below,
        )
        high_below = max(low_below + 0.15, 0.15)

    use_history = _resolve(ctx, env, "use_history", "ADAPTIVE_EFFORT_USE_HISTORY", True, _as_bool)
    history_turns = max(
        0,
        _resolve(
            ctx,
            env,
            "history_turns",
            "ADAPTIVE_EFFORT_HISTORY_TURNS",
            3,
            _as_int,
        ),
    )

    conversation_effort = _resolve(
        ctx,
        env,
        "conversation_effort",
        "ADAPTIVE_EFFORT_CONVERSATION_EFFORT",
        True,
        _as_bool,
    )
    conversation_history_turns = max(
        0,
        _resolve(
            ctx,
            env,
            "conversation_history_turns",
            "ADAPTIVE_EFFORT_CONVERSATION_HISTORY_TURNS",
            0,
            _as_int,
        ),
    )
    conversation_history_cap = _resolve(
        ctx,
        env,
        "conversation_history_cap",
        "ADAPTIVE_EFFORT_CONVERSATION_HISTORY_CAP",
        100,
        _as_int,
    )
    if conversation_history_cap <= 0:
        conversation_history_cap = 100
    conversation_aggregation = str(
        _resolve(
            ctx,
            env,
            "conversation_aggregation",
            "ADAPTIVE_EFFORT_CONVERSATION_AGGREGATION",
            "max",
            lambda value, default: str(value).strip().lower(),
        )
    )
    if conversation_aggregation not in {"max", "weighted", "mean"}:
        logger.warning(
            "adaptive-effort: unknown conversation_aggregation %r; using max",
            conversation_aggregation,
        )
        conversation_aggregation = "max"
    conversation_decay = _resolve(
        ctx,
        env,
        "conversation_decay",
        "ADAPTIVE_EFFORT_CONVERSATION_DECAY",
        0.75,
        _as_float,
    )
    if not 0 < conversation_decay <= 1:
        logger.warning(
            "adaptive-effort: conversation_decay must be in (0, 1]; using 0.75"
        )
        conversation_decay = 0.75

    metrics_enabled = _resolve(
        ctx, env, "metrics_enabled", "ADAPTIVE_EFFORT_METRICS_ENABLED", True, _as_bool
    )
    log_message_content = _resolve(
        ctx,
        env,
        "log_message_content",
        "ADAPTIVE_EFFORT_LOG_MESSAGE_CONTENT",
        True,
        _as_bool,
    )

    metrics_path_value = _resolve(
        ctx, env, "metrics_path", "ADAPTIVE_EFFORT_METRICS_PATH", "", lambda v, d: str(v)
    )
    metrics_path = (
        Path(str(metrics_path_value)).expanduser()
        if metrics_path_value not in (None, "")
        else _DEFAULT_METRICS
    )

    ollama_base_url = _resolve(
        ctx,
        env,
        "ollama_base_url",
        "OLLAMA_HOST",
        "http://localhost:11434",
        lambda v, d: str(v),
    )
    ollama_timeout = _resolve(
        ctx, env, "ollama_timeout", "ADAPTIVE_EFFORT_OLLAMA_TIMEOUT", 10.0, _as_float
    )
    bge_m3_model = _resolve(
        ctx,
        env,
        "bge_m3_model",
        "ADAPTIVE_EFFORT_BGE_M3_MODEL",
        "bge-m3",
        lambda v, d: str(v),
    )
    minilm_model = _resolve(
        ctx,
        env,
        "minilm_model",
        "ADAPTIVE_EFFORT_MINILM_MODEL",
        _DEFAULT_MINILM,
        lambda v, d: str(v),
    )
    respect_explicit = _resolve(
        ctx,
        env,
        "respect_explicit_reasoning",
        "ADAPTIVE_EFFORT_RESPECT_EXPLICIT_REASONING",
        True,
        _as_bool,
    )

    return Settings(
        enabled=enabled,
        backend=backend,
        policy=ScoringPolicy(low_below=low_below, high_below=high_below),
        use_history=use_history,
        history_turns=history_turns,
        conversation_effort=conversation_effort,
        conversation_history_turns=conversation_history_turns,
        conversation_history_cap=conversation_history_cap,
        conversation_aggregation=conversation_aggregation,
        conversation_decay=conversation_decay,
        metrics_enabled=metrics_enabled,
        log_message_content=log_message_content,
        metrics_path=metrics_path,
        ollama_base_url=ollama_base_url,
        ollama_timeout=ollama_timeout,
        bge_m3_model=bge_m3_model,
        minilm_model=minilm_model,
        respect_explicit_reasoning=respect_explicit,
    )
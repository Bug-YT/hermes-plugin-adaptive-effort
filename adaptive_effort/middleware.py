"""The ``llm_request`` middleware that injects adaptive reasoning effort."""

from __future__ import annotations

import copy
import logging
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

from .classification import build_classifier
from .classification.heuristic import HeuristicClassifier
from .config import Settings, load_settings
from .conversation import combine_conversation
from .metrics import write_decision
from .providers import apply_effort, detect_family
from .scoring import Score

logger = logging.getLogger(__name__)

_CRON_HEADER = "[IMPORTANT: You are running as a scheduled cron job"


def _content_text(content: Any) -> str:
    """Extract text from a string or a list of content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text"
        )
    return ""


def extract_last_user_message(messages: Sequence[Any]) -> str:
    """Return the text of the last user message, stripping cron boilerplate."""
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content", "")
        if not isinstance(content, (str, list)):
            continue

        text = _content_text(content)

        if text.startswith(_CRON_HEADER):
            close_idx = text.find("]\n\n")
            if close_idx != -1:
                text = text[close_idx + 3:]
        return text
    return ""


def extract_previous_user_messages(
    messages: Sequence[Any],
    *,
    limit: int = 0,
    cap: int = 100,
) -> list[str]:
    """Return previous user texts, oldest first, excluding the current message.

    ``limit`` counts user turns (0 = all).  ``cap`` bounds the result for very
    long sessions; the final *cap* messages are kept.
    """
    last_user_index = None
    for index, message in enumerate(messages or []):
        if isinstance(message, dict) and message.get("role") == "user":
            last_user_index = index
    if last_user_index is None:
        return []

    texts: list[str] = []
    for message in messages[:last_user_index]:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _content_text(message.get("content", "")).strip()
        if text:
            texts.append(text)

    if limit and limit > 0:
        texts = texts[-limit:]
    if cap and cap > 0:
        texts = texts[-cap:]
    return texts


def _history_before(messages: Sequence[Any], limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    last_user_index = None
    for index, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            last_user_index = index
    if last_user_index is None:
        return []
    return list(messages[:last_user_index])[-limit:]


@lru_cache(maxsize=1)
def _config_default_effort() -> Optional[str]:
    """Read Hermes' configured default effort, if available."""
    try:
        import yaml
        from hermes_constants import get_hermes_home

        config_path = get_hermes_home() / "config.yaml"
        if not config_path.exists():
            return None
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        effort = config.get("agent", {}).get("reasoning_effort")
        return str(effort).strip().lower() if effort else None
    except Exception:
        return None


def clear_config_default_cache() -> None:
    """Test/utility hook: forget the cached Hermes config default."""
    _config_default_effort.cache_clear()


def _explicit_effort(
    request: dict[str, Any],
    context: dict[str, Any],
) -> Optional[str]:
    """Return an explicit effort override, ``""`` for an explicit disable, else None.

    Hermes 0.23.6 does not expose the original ``reasoning_config`` to request
    middleware, so this is best-effort for versions that do pass it through.
    """
    reasoning_config = request.get("reasoning_config")
    if not isinstance(reasoning_config, dict):
        reasoning_config = context.get("reasoning_config")
    if not isinstance(reasoning_config, dict):
        return None

    if reasoning_config.get("enabled") is False:
        return ""
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    return effort or None


def make_middleware(
    settings: Settings,
    classifier: Any = None,
):
    """Build the ``llm_request`` middleware callback."""
    classifier = classifier or build_classifier(settings)
    # Previous messages are scored with the cheap, dependency-free heuristic so
    # conversation carryover does not require an embedding model per turn.
    history_classifier = HeuristicClassifier(policy=settings.policy, history_turns=0)

    def on_llm_request(**kwargs: Any) -> Optional[dict[str, Any]]:
        request = kwargs.get("request")
        if not isinstance(request, dict):
            return None

        api_mode = kwargs.get("api_mode") or request.get("api_mode")
        if api_mode and api_mode != "chat_completions":
            # The parameter shapes below are OpenAI chat-completions specific.
            return None

        messages = request.get("messages")
        if not isinstance(messages, list):
            return None

        model = str(kwargs.get("model") or request.get("model") or "")
        if not detect_family(model):
            return None

        user_message = extract_last_user_message(messages)
        if not user_message:
            return None

        explicit = _explicit_effort(request, kwargs)
        if explicit is not None:
            if explicit == "" or (
                settings.respect_explicit_reasoning
                and explicit != _config_default_effort()
            ):
                return None

        history = _history_before(messages, settings.history_turns) if settings.use_history else None
        score: Score = classifier.classify(user_message, history)

        if settings.conversation_effort:
            previous_messages = extract_previous_user_messages(
                messages,
                limit=settings.conversation_history_turns,
                cap=settings.conversation_history_cap,
            )
            if previous_messages:
                previous_scores = [
                    history_classifier.classify(message, None)
                    for message in previous_messages
                ]
                score = combine_conversation(
                    score,
                    previous_scores,
                    mode=settings.conversation_aggregation,
                    decay=settings.conversation_decay,
                    policy=settings.policy,
                )

        updated_request = copy.deepcopy(request)
        applied_family = apply_effort(updated_request, score.effort, model)
        if applied_family is None:
            return None

        if settings.metrics_enabled:
            write_decision(
                settings,
                session_id=str(kwargs.get("session_id") or "")[:64],
                user_message=user_message,
                score=score.score,
                effort=score.effort,
                signals=score.signals,
                model=model,
                base_url=str(kwargs.get("base_url") or "")[:80],
                user_override=False,
                injected=True,
                conversation_len=len(messages),
                backend=score.backend,
            )

        logger.info(
            "adaptive-effort: %s | model=%s family=%s",
            score.backend,
            model,
            applied_family,
        )
        return {
            "request": updated_request,
            "source": "adaptive-effort",
            "reason": f"{score.effort} via {score.backend}",
        }

    return on_llm_request


def register(ctx: Any) -> None:
    """Register the plugin with Hermes (used by the package public API)."""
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
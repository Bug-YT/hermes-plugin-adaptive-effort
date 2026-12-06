"""JSONL telemetry for routing decisions.

One line per request, appended to
``~/.hermes/logs/adaptive-effort.jsonl`` (configurable).  Telemetry must never
break a request: write failures are logged and swallowed.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import Settings

logger = logging.getLogger(__name__)

_MAX_MESSAGE_LEN = 500
_EFFORTS = ("low", "high", "max")


def _entry(
    *,
    session_id: str,
    user_message: str,
    score: float,
    effort: str,
    signals: list[str],
    model: str,
    base_url: str,
    user_override: bool,
    injected: bool,
    conversation_len: int,
    backend: str,
    log_message_content: bool,
) -> dict[str, Any]:
    return {
        "ts": time.time(),
        "iso": datetime.now(timezone.utc).astimezone().isoformat(),
        "session_id": session_id,
        "user_message": user_message[:_MAX_MESSAGE_LEN] if log_message_content else "",
        "msg_len": len(user_message),
        "word_count": len(user_message.split()),
        "score": round(score, 4),
        "effort": effort,
        "backend": backend,
        "signals": list(signals),
        "model": model,
        "base_url": base_url,
        "user_override": user_override,
        "injected": injected,
        "conversation_len": conversation_len,
        "log_message_content": log_message_content,
    }


def write_decision(
    settings: Settings,
    *,
    session_id: str,
    user_message: str,
    score: float,
    effort: str,
    signals: list[str],
    model: str,
    base_url: str,
    user_override: bool = False,
    injected: bool = True,
    conversation_len: int = 0,
    backend: str = "heuristic",
) -> None:
    """Append one routing decision, silently degrading on filesystem errors."""
    if not settings.metrics_enabled:
        return
    entry = _entry(
        session_id=session_id,
        user_message=user_message or "",
        score=score,
        effort=effort,
        signals=list(signals),
        model=model or "",
        base_url=base_url or "",
        user_override=user_override,
        injected=injected,
        conversation_len=conversation_len,
        backend=backend,
        log_message_content=settings.log_message_content,
    )
    try:
        path = Path(settings.metrics_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("adaptive-effort: could not write metric to %s: %s", settings.metrics_path, exc)


def read_decisions(
    path: Optional[str | Path] = None,
    *,
    limit: Optional[int] = None,
    effort_filter: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Read decisions in chronological order (oldest first)."""
    source = Path(path).expanduser() if path else None
    if source is None:
        return []
    if not source.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if effort_filter and entry.get("effort") != effort_filter:
                    continue
                entries.append(entry)
    except OSError as exc:
        logger.warning("adaptive-effort: could not read metrics from %s: %s", source, exc)
        return []
    if limit is not None:
        entries = entries[: max(0, limit)]
    return entries


def recent_decisions(
    path: Optional[str | Path] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return the newest *limit* decisions, newest first."""
    entries = read_decisions(path)
    return entries[-max(0, limit):][::-1] if limit > 0 else []


def summarize(entries: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate decisions into counts and averages."""
    rows = list(entries)
    if not rows:
        return {"total": 0}
    efforts = {tier: 0 for tier in _EFFORTS}
    total_score = 0.0
    for entry in rows:
        effort = entry.get("effort", "unknown")
        efforts[effort] = efforts.get(effort, 0) + 1
        try:
            total_score += float(entry.get("score", 0.0))
        except (TypeError, ValueError):
            pass
    return {
        "total": len(rows),
        "efforts": efforts,
        "avg_score": round(total_score / len(rows), 4),
        "first": rows[0].get("iso"),
        "last": rows[-1].get("iso"),
    }
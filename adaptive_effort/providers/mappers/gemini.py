"""Google Gemini reasoning control (2.5 thinkingBudget and 3+ thinkingLevel)."""

from __future__ import annotations

import re
from typing import Any

from ..base import ProviderSpec, get_extra_body

_GEMINI25_RE = re.compile(r"gemini[_-]?2[._]5")
_GEMINI3_RE = re.compile(r"gemini[_-]?3(?![\d])")
_BUDGETS = {"low": 128, "high": 8192, "max": 24576}
_LEVELS = {"low": "low", "high": "medium", "max": "high"}


def _detect_25(model: str) -> bool:
    return _GEMINI25_RE.search(model) is not None


def _detect_3(model: str) -> bool:
    return _GEMINI3_RE.search(model) is not None


def _apply_gemini(
    api_kwargs: dict[str, Any],
    effort: str,
    field_name: str,
    values: dict[str, Any],
) -> None:
    extra_body = get_extra_body(api_kwargs)
    value = values.get(effort, values["high"])

    # Hermes nests the Google payload under extra_body.extra_body.google for
    # OpenAI-compatible Gemini endpoints; keep that shape when it is present.
    nested = extra_body.get("extra_body")
    if isinstance(nested, dict) and isinstance(nested.get("google"), dict):
        nested["google"]["thinking_config"] = {field_name: value}
        extra_body.pop("thinking_config", None)
    else:
        extra_body["thinking_config"] = {field_name: value}


def _apply_25(api_kwargs: dict[str, Any], effort: str) -> None:
    _apply_gemini(api_kwargs, effort, "thinkingBudget", _BUDGETS)


def _apply_3(api_kwargs: dict[str, Any], effort: str) -> None:
    _apply_gemini(api_kwargs, effort, "thinkingLevel", _LEVELS)


SPEC_GEMINI25 = ProviderSpec(
    "gemini25",
    _detect_25,
    _apply_25,
    "Google Gemini 2.5 (thinkingBudget)",
)

SPEC_GEMINI3 = ProviderSpec(
    "gemini3",
    _detect_3,
    _apply_3,
    "Google Gemini 3+ (thinkingLevel)",
)
"""OpenAI GPT-5+ reasoning control."""

from __future__ import annotations

import re

from typing import Any

from ..base import ProviderSpec

_OPENAI_RE = re.compile(r"(?:gpt-5|o3|o4|o5)(?![0-9])")
_EFFORT_MAP = {"low": "minimal", "high": "medium", "max": "high"}


def _detect(model: str) -> bool:
    return _OPENAI_RE.search(model) is not None


def _apply(api_kwargs: dict[str, Any], effort: str) -> None:
    api_kwargs["reasoning_effort"] = _EFFORT_MAP.get(effort, "medium")


SPEC = ProviderSpec(
    "openai",
    _detect,
    _apply,
    "OpenAI GPT-5+ / o-series (reasoning_effort)",
)
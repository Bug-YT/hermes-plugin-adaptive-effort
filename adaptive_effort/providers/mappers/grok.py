"""xAI Grok 4+ reasoning control."""

from __future__ import annotations

import re

from typing import Any

from ..base import ProviderSpec, get_extra_body

_GROK_RE = re.compile(r"grok[_-]?4(?!\d)")


def _detect(model: str) -> bool:
    return _GROK_RE.search(model) is not None


def _apply(api_kwargs: dict[str, Any], effort: str) -> None:
    extra_body = get_extra_body(api_kwargs)
    api_kwargs.pop("reasoning_effort", None)
    extra_body["reasoning"] = {
        "enabled": True,
        "effort": "high" if effort in ("high", "max") else "low",
    }


SPEC = ProviderSpec(
    "grok",
    _detect,
    _apply,
    "xAI Grok 4+ (extra_body.reasoning)",
)
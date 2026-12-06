"""DeepSeek V4 reasoning control."""

from __future__ import annotations

import re

from typing import Any

from ..base import ProviderSpec, get_extra_body

_DEEPSEEK_RE = re.compile(r"deepseek(?:-v4|-r2|-reasoner)(?![0-9])")


def _detect(model: str) -> bool:
    return _DEEPSEEK_RE.search(model) is not None


def _apply(api_kwargs: dict[str, Any], effort: str) -> None:
    extra_body = get_extra_body(api_kwargs)
    if effort == "low":
        extra_body["thinking"] = {"type": "disabled"}
        api_kwargs.pop("reasoning_effort", None)
    else:
        extra_body["thinking"] = {"type": "enabled"}
        api_kwargs["reasoning_effort"] = effort


SPEC = ProviderSpec(
    "deepseek",
    _detect,
    _apply,
    "DeepSeek V4/R2/Reasoner (reasoning_effort + thinking toggle)",
)
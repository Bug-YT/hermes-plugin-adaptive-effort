"""Qwen 3+ reasoning control."""

from __future__ import annotations

import re
from typing import Any

from ..base import ProviderSpec, get_extra_body

_QWEN_RE = re.compile(r"qwen[_-]?3(?![\d])")


def _detect(model: str) -> bool:
    return _QWEN_RE.search(model) is not None


def _apply(api_kwargs: dict[str, Any], effort: str) -> None:
    get_extra_body(api_kwargs)["enable_thinking"] = effort in ("high", "max")


SPEC = ProviderSpec(
    "qwen",
    _detect,
    _apply,
    "Qwen 3+ (enable_thinking toggle)",
)
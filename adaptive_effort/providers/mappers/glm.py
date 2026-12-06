"""Z.ai GLM reasoning control (GLM-5.2 and GLM-4.5+)."""

from __future__ import annotations

import re

from typing import Any

from ..base import ProviderSpec, get_extra_body

_GLM52_RE = re.compile(r"glm[_-]?5[-._]?2")
_GLM45_RE = re.compile(r"glm[_-]?(?:4[-._](?:5|6|7)|5(?:[-._]?1)?(?![\d.]))")


def _detect_52(model: str) -> bool:
    return _GLM52_RE.search(model) is not None


def _detect_45(model: str) -> bool:
    return _GLM45_RE.search(model) is not None


def _apply_glm52(api_kwargs: dict[str, Any], effort: str) -> None:
    extra_body = get_extra_body(api_kwargs)
    if effort == "low":
        extra_body["thinking"] = {"type": "disabled"}
        api_kwargs.pop("reasoning_effort", None)
    else:
        api_kwargs["reasoning_effort"] = effort
        extra_body.pop("thinking", None)


def _apply_glm45(api_kwargs: dict[str, Any], effort: str) -> None:
    extra_body = get_extra_body(api_kwargs)
    thinking_on = effort in ("high", "max")
    extra_body["thinking"] = {"type": "enabled" if thinking_on else "disabled"}
    api_kwargs.pop("reasoning_effort", None)


SPEC_GLM52 = ProviderSpec(
    "glm52",
    _detect_52,
    _apply_glm52,
    "Z.ai GLM-5.2 (reasoning_effort + thinking toggle)",
)

SPEC_GLM45 = ProviderSpec(
    "glm45",
    _detect_45,
    _apply_glm45,
    "Z.ai GLM-4.5+ (thinking toggle only)",
)
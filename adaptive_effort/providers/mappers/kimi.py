"""Kimi / Moonshot reasoning control."""

from __future__ import annotations

import re

from typing import Any

from ..base import ProviderSpec, get_extra_body

_KIMI_RE = re.compile(r"(?:^|[-_])(?:k3|kimi|moonshot)(?:[-_]|$)")


def _detect(model: str) -> bool:
    return _KIMI_RE.search(model) is not None


def _apply(api_kwargs: dict[str, Any], effort: str) -> None:
    extra_body = get_extra_body(api_kwargs)
    if effort == "low":
        extra_body["thinking"] = {"type": "disabled"}
        api_kwargs.pop("reasoning_effort", None)
    else:
        api_kwargs["reasoning_effort"] = effort
        extra_body["thinking"] = {"type": "enabled"}


SPEC = ProviderSpec(
    "kimi",
    _detect,
    _apply,
    "Kimi K3 / Moonshot (reasoning_effort + thinking toggle)",
)
"""Provider abstraction: a model family and how it maps effort tiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

Effort = str


@dataclass(frozen=True)
class ProviderSpec:
    """Detection and request-shaping rules for one model family."""

    family: str
    detect: Callable[[str], bool]
    apply: Callable[[dict[str, Any], Effort], None]
    description: str = ""


def get_extra_body(api_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return the request's ``extra_body`` mapping, creating it when needed."""
    extra_body = api_kwargs.get("extra_body")
    if not isinstance(extra_body, dict):
        extra_body = {}
        api_kwargs["extra_body"] = extra_body
    return extra_body
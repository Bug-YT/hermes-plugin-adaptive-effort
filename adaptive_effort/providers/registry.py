"""Model-family registry and dispatch."""

from __future__ import annotations

import re
from typing import Any

from .base import ProviderSpec
from .mappers.deepseek import SPEC as DEEPSEEK_SPEC
from .mappers.glm import SPEC_GLM45, SPEC_GLM52
from .mappers.grok import SPEC as GROK_SPEC
from .mappers.gemini import SPEC_GEMINI25, SPEC_GEMINI3
from .mappers.kimi import SPEC as KIMI_SPEC
from .mappers.openai import SPEC as OPENAI_SPEC
from .mappers.qwen import SPEC as QWEN_SPEC

# Order matters: more specific families must be tested before their parents
# (e.g. GLM-5.2 before the GLM-4.5+ catch-all).
_SPECS: tuple[ProviderSpec, ...] = (
    KIMI_SPEC,
    SPEC_GLM52,
    SPEC_GLM45,
    OPENAI_SPEC,
    DEEPSEEK_SPEC,
    GROK_SPEC,
    SPEC_GEMINI25,
    SPEC_GEMINI3,
    QWEN_SPEC,
)

_BY_FAMILY: dict[str, ProviderSpec] = {spec.family: spec for spec in _SPECS}


def normalize_model(model: str) -> str:
    """Lowercase a model name and drop provider prefixes / aliases."""
    normalized = (model or "").strip().lower()
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    normalized = re.sub(r":(?:free|preview|latest|thinking)$", "", normalized)
    return normalized


def detect_family(model: str) -> str:
    """Return the provider family key for *model*, or ``""`` when unsupported."""
    normalized = normalize_model(model)
    for spec in _SPECS:
        if spec.detect(normalized):
            return spec.family
    return ""


def spec_for_family(family: str) -> ProviderSpec | None:
    return _BY_FAMILY.get(family)


def apply_effort(
    api_kwargs: dict[str, Any],
    effort: str,
    model: str,
) -> str | None:
    """Inject *effort* into *api_kwargs* for *model*.

    Returns the matched family key, or ``None`` when the model is unsupported or
    the effort tier is invalid.
    """
    if effort not in ("low", "high", "max"):
        return None
    family = detect_family(model)
    if not family:
        return None
    _BY_FAMILY[family].apply(api_kwargs, effort)
    return family


def supported_families() -> tuple[str, ...]:
    return tuple(spec.family for spec in _SPECS)
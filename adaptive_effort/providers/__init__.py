"""Provider families and effort mapping."""

from .base import ProviderSpec, get_extra_body
from .registry import (
    apply_effort,
    detect_family,
    normalize_model,
    spec_for_family,
    supported_families,
)

__all__ = [
    "ProviderSpec",
    "get_extra_body",
    "apply_effort",
    "detect_family",
    "normalize_model",
    "spec_for_family",
    "supported_families",
]
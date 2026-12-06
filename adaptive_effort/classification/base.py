"""Classification interface shared by all complexity backends."""

from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence, runtime_checkable

from ..scoring import Score


@runtime_checkable
class Classifier(Protocol):
    """Minimal contract used by the request middleware."""

    backend: str

    def classify(
        self,
        message: str,
        history: Optional[Sequence[Any]] = None,
    ) -> Score:
        """Return a score for *message*, optionally using prior conversation."""
        ...
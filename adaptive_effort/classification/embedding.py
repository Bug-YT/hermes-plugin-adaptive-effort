"""Embedding-based complexity classification.

Two local backends are supported:

* **bge-m3** through Ollama's HTTP API (no Python model dependencies).
* **MiniLM** through ``sentence-transformers`` (optional dependency).

Both compare the message against 90 pre-encoded reference texts.  If no backend
can be loaded, the classifier falls back to the deterministic heuristic scorer.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

from ..config import Settings
from ..scoring import Score, score_complexity

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).resolve().parents[2] / "model"
_BGE_M3_REFERENCES = _MODEL_DIR / "reference_embeddings_bge_m3.npz"
_MINILM_REFERENCES = _MODEL_DIR / "reference_embeddings.npz"
_TIERS = ("low", "high", "max")


class Embedder(Protocol):
    """Minimal text-embedding contract."""

    name: str

    def embed(self, text: str) -> Optional[Sequence[float]]:
        ...


@dataclass(frozen=True)
class ReferenceSet:
    """Normalized reference embeddings and their tier labels."""

    embeddings: Any
    labels: tuple[str, ...]


def _load_references(path: Path) -> Optional[ReferenceSet]:
    try:
        import numpy as np
    except ImportError:
        logger.warning("adaptive-effort: numpy is not installed; embedding backend unavailable")
        return None
    if not path.exists():
        logger.warning("adaptive-effort: reference embeddings not found: %s", path)
        return None
    try:
        data = np.load(path, allow_pickle=True)
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        labels = tuple(str(label) for label in data["labels"])
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.where(norms == 0, 1.0, norms)
        return ReferenceSet(embeddings=embeddings, labels=labels)
    except Exception as exc:
        logger.warning("adaptive-effort: could not load %s: %s", path.name, exc)
        return None


class OllamaEmbedder:
    """Embed texts with a model served by Ollama."""

    name = "bge_m3"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 10.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self._base_url}/api/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def available(self) -> bool:
        try:
            self._post({"model": self._model, "prompt": "ping"})
            return True
        except Exception:
            return False

    def embed(self, text: str) -> Optional[Sequence[float]]:
        try:
            data = self._post({"model": self._model, "prompt": text})
            embedding = data.get("embedding")
            if not embedding:
                return None
            return [float(value) for value in embedding]
        except Exception as exc:
            logger.warning("adaptive-effort: Ollama embedding failed: %s", exc)
            return None


class MiniLMEmbedder:
    """Embed texts with a sentence-transformers MiniLM model."""

    name = "minilm"

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None

    def available(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError:
            return False
        try:
            self._model = SentenceTransformer(self._model_name)
            return True
        except Exception as exc:
            logger.warning("adaptive-effort: MiniLM load failed: %s", exc)
            return False

    def embed(self, text: str) -> Optional[Sequence[float]]:
        if self._model is None:
            return None
        try:
            vector = self._model.encode(
                [text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            return [float(value) for value in vector]
        except Exception as exc:
            logger.warning("adaptive-effort: MiniLM embedding failed: %s", exc)
            return None


class EmbeddingClassifier:
    """Classifier backed by local embeddings, with heuristic fallback."""

    def __init__(
        self,
        settings: Settings,
        embedder: Optional[Embedder] = None,
        references: Optional[ReferenceSet] = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._references = references
        self._loaded = embedder is not None and references is not None
        self._load_attempted = False

    @property
    def backend(self) -> str:
        return self._embedder.name if self._embedder is not None else "embedding"

    def _load(self) -> bool:
        if self._loaded or self._load_attempted:
            return self._loaded
        self._load_attempted = True

        forced = self._settings.backend
        order = ["bge_m3", "minilm"] if forced == "auto" else [forced]

        for backend in order:
            if backend == "bge_m3":
                embedder = OllamaEmbedder(
                    self._settings.ollama_base_url,
                    self._settings.bge_m3_model,
                    self._settings.ollama_timeout,
                )
                references = _load_references(_BGE_M3_REFERENCES)
            else:
                embedder = MiniLMEmbedder(self._settings.minilm_model)
                references = _load_references(_MINILM_REFERENCES)

            if references is None or not embedder.available():
                continue

            self._embedder = embedder
            self._references = references
            self._loaded = True
            logger.info(
                "adaptive-effort: embedding backend=%s references=%d dim=%s",
                embedder.name,
                len(references.labels),
                getattr(references.embeddings, "shape", None),
            )
            return True

        logger.info("adaptive-effort: no embedding backend available; using heuristic")
        return False

    def classify(
        self,
        message: str,
        history: Optional[Sequence[Any]] = None,
    ) -> Score:
        # The embedding backend is stateless; history only matters for the heuristic.
        if not self._load():
            return score_complexity(
                message,
                history,
                policy=self._settings.policy,
                history_turns=self._settings.history_turns,
            )
        if not message or not message.strip():
            return Score(
                score=0.0,
                effort="low",
                signals=["empty message"],
                backend=self.backend,
            )

        embedder = self._embedder
        references = self._references
        if embedder is None or references is None:
            return score_complexity(
                message,
                history,
                policy=self._settings.policy,
                history_turns=self._settings.history_turns,
            )

        try:
            import numpy as np

            embedding = embedder.embed(message)
            if not embedding:
                raise RuntimeError("embedding backend returned no vector")

            query = np.asarray(embedding, dtype=np.float32)
            norm = float(np.linalg.norm(query))
            if norm > 0:
                query = query / norm

            similarities = references.embeddings @ query
            tier_scores: dict[str, float] = {}
            for tier in _TIERS:
                values = sorted(
                    (
                        float(score)
                        for score, label in zip(similarities, references.labels)
                        if label == tier
                    ),
                    reverse=True,
                )
                tier_scores[tier] = float(np.mean(values[:3])) if values else 0.0

            best_tier = max(tier_scores, key=lambda tier: tier_scores[tier])
            best_score = tier_scores[best_tier]
            ranked = sorted(tier_scores.values(), reverse=True)
            if len(ranked) >= 2 and ranked[0] - ranked[1] < 0.03:
                # Ambiguous: prefer the middle tier rather than guessing.
                best_tier = "high"
                best_score = tier_scores["high"]

            if best_tier == "low":
                mapped = -0.25 if best_score > 0.5 else -0.05
            elif best_tier == "high":
                mapped = 0.05 if best_score > 0.5 else 0.0
            else:
                mapped = 0.20 if best_score > 0.5 else 0.15

            signals = [
                f"backend:{self.backend}",
                f"tier:{best_tier}",
                f"cosine={best_score:.3f}",
                f"low={tier_scores['low']:.2f}",
                f"high={tier_scores['high']:.2f}",
                f"max={tier_scores['max']:.2f}",
            ]
            return Score(
                score=round(mapped, 4),
                effort=best_tier,
                signals=signals,
                backend=self.backend,
            )
        except Exception as exc:
            logger.warning(
                "adaptive-effort: embedding classification failed (%s); using heuristic",
                exc,
            )
            return score_complexity(
                message,
                history,
                policy=self._settings.policy,
                history_turns=self._settings.history_turns,
            )
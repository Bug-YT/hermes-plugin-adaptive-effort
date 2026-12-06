import json
from unittest.mock import patch

import numpy as np
import pytest

from adaptive_effort.classification.embedding import (
    EmbeddingClassifier,
    MiniLMEmbedder,
    OllamaEmbedder,
    ReferenceSet,
    _load_references,
    _MINILM_REFERENCES,
)
from adaptive_effort.config import Settings, ScoringPolicy
from adaptive_effort.classification.heuristic import HeuristicClassifier


class FakeEmbedder:
    name = "fake"

    def __init__(self, vector):
        self.vector = vector
        self.calls = 0

    def embed(self, text):
        self.calls += 1
        return self.vector


def test_heuristic_classifier_uses_policy():
    classifier = HeuristicClassifier(ScoringPolicy(low_below=-1, high_below=100), history_turns=2)
    result = classifier.classify("implement a distributed microservice system")
    assert result.backend == "heuristic"
    assert result.effort == "high"


def test_embedding_classifier_selects_tier():
    references = ReferenceSet(
        embeddings=np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32),
        labels=("low", "high", "max"),
    )
    classifier = EmbeddingClassifier(
        Settings(),
        embedder=FakeEmbedder([1, 0]),
        references=references,
    )
    result = classifier.classify("hello")
    assert result.effort == "low"
    assert result.backend == "fake"
    assert any(signal.startswith("backend:") for signal in result.signals)


def test_embedding_classifier_ambiguous_margin_goes_high():
    references = ReferenceSet(
        embeddings=np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32),
        labels=("low", "high", "max"),
    )
    classifier = EmbeddingClassifier(
        Settings(),
        embedder=FakeEmbedder([1, 0]),
        references=references,
    )
    assert classifier.classify("hello").effort == "high"


def test_embedding_classifier_falls_back_when_embedding_missing():
    references = ReferenceSet(
        embeddings=np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32),
        labels=("low", "high", "max"),
    )

    class NoneEmbedder:
        name = "none"

        def embed(self, text):
            return None

    classifier = EmbeddingClassifier(Settings(), embedder=NoneEmbedder(), references=references)
    result = classifier.classify("hello")
    assert result.backend == "heuristic"
    assert result.effort == "low"


def test_embedding_classifier_falls_back_without_backend(monkeypatch):
    class Unavailable:
        name = "bge_m3"

        def available(self):
            return False

    monkeypatch.setattr(
        "adaptive_effort.classification.embedding.OllamaEmbedder",
        lambda *args, **kwargs: Unavailable(),
    )
    classifier = EmbeddingClassifier(Settings(backend="bge_m3"))
    result = classifier.classify("hello")
    assert result.backend == "heuristic"


def test_ollama_embedder_posts_prompt():
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    embedder = OllamaEmbedder("http://ollama.test", "bge-m3", timeout=1)
    with patch(
        "adaptive_effort.classification.embedding.urllib.request.urlopen",
        return_value=FakeResponse({"embedding": [0.5, 1.5]}),
    ) as urlopen:
        assert embedder.embed("hello") == [0.5, 1.5]
    request = urlopen.call_args[0][0]
    assert request.full_url == "http://ollama.test/api/embeddings"


def test_real_reference_assets_load():
    references = _load_references(_MINILM_REFERENCES)
    assert references is not None
    assert references.embeddings.shape == (90, 384)
    assert set(references.labels) == {"low", "high", "max"}
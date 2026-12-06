from pathlib import Path

from adaptive_effort.config import Settings, load_settings


class FakeContext:
    def __init__(self, values=None):
        self.values = values or {}

    def get_config(self, key, default=None):
        return self.values.get(key, default)


def test_defaults():
    settings = load_settings(environ={})
    assert isinstance(settings, Settings)
    assert settings.enabled is True
    assert settings.backend == "auto"
    assert settings.policy.low_below == 0.0
    assert settings.policy.high_below == 0.15
    assert settings.use_history is True
    assert settings.history_turns == 3
    assert settings.metrics_enabled is True
    assert settings.log_message_content is True
    assert settings.metrics_path == Path.home() / ".hermes" / "logs" / "adaptive-effort.jsonl"


def test_conversation_defaults():
    settings = load_settings(environ={})
    assert settings.conversation_effort is True
    assert settings.conversation_history_turns == 0
    assert settings.conversation_history_cap == 100
    assert settings.conversation_aggregation == "max"
    assert settings.conversation_decay == 0.75


def test_conversation_environment_overrides():
    settings = load_settings(
        environ={
            "ADAPTIVE_EFFORT_CONVERSATION_EFFORT": "false",
            "ADAPTIVE_EFFORT_CONVERSATION_HISTORY_TURNS": "5",
            "ADAPTIVE_EFFORT_CONVERSATION_HISTORY_CAP": "10",
            "ADAPTIVE_EFFORT_CONVERSATION_AGGREGATION": "weighted",
            "ADAPTIVE_EFFORT_CONVERSATION_DECAY": "0.5",
        }
    )
    assert settings.conversation_effort is False
    assert settings.conversation_history_turns == 5
    assert settings.conversation_history_cap == 10
    assert settings.conversation_aggregation == "weighted"
    assert settings.conversation_decay == 0.5


def test_invalid_conversation_settings_fall_back_to_defaults():
    settings = load_settings(
        environ={
            "ADAPTIVE_EFFORT_CONVERSATION_AGGREGATION": "bogus",
            "ADAPTIVE_EFFORT_CONVERSATION_DECAY": "0",
            "ADAPTIVE_EFFORT_CONVERSATION_HISTORY_CAP": "0",
        }
    )
    assert settings.conversation_aggregation == "max"
    assert settings.conversation_decay == 0.75
    assert settings.conversation_history_cap == 100


def test_environment_overrides():
    settings = load_settings(
        environ={
            "ADAPTIVE_EFFORT_BACKEND": "minilm",
            "ADAPTIVE_EFFORT_HIGH_BELOW": "0.5",
            "ADAPTIVE_EFFORT_HISTORY_TURNS": "0",
            "ADAPTIVE_EFFORT_METRICS_PATH": "~/tmp/artex.jsonl",
            "ADAPTIVE_EFFORT_BGE_M3_MODEL": "custom-bge",
        }
    )
    assert settings.backend == "minilm"
    assert settings.policy.high_below == 0.5
    assert settings.history_turns == 0
    assert settings.metrics_path == Path("~/tmp/artex.jsonl").expanduser()
    assert settings.bge_m3_model == "custom-bge"


def test_context_settings_and_env_precedence():
    ctx = FakeContext({"backend": "heuristic", "enabled": False, "history_turns": 1})
    settings = load_settings(ctx=ctx, environ={})
    assert settings.enabled is False
    assert settings.backend == "heuristic"
    assert settings.history_turns == 1

    settings = load_settings(ctx=ctx, environ={"ADAPTIVE_EFFORT_BACKEND": "bge_m3"})
    assert settings.backend == "bge_m3"
    assert settings.enabled is False  # ctx still wins for booleans not overridden by env


def test_unknown_backend_falls_back_to_auto():
    assert load_settings(environ={"ADAPTIVE_EFFORT_BACKEND": "nonsense"}).backend == "auto"


def test_inverted_thresholds_are_corrected():
    settings = load_settings(
        environ={
            "ADAPTIVE_EFFORT_LOW_BELOW": "0.2",
            "ADAPTIVE_EFFORT_HIGH_BELOW": "0.1",
        }
    )
    assert settings.policy.high_below > settings.policy.low_below


def test_metrics_path_expansion():
    settings = load_settings(environ={"ADAPTIVE_EFFORT_METRICS_PATH": "~/x.jsonl"})
    assert settings.metrics_path == Path("~/x.jsonl").expanduser()


def test_string_settings_are_coerced():
    settings = load_settings(
        environ={
            "ADAPTIVE_EFFORT_BGE_M3_MODEL": "bge-m3-custom",
            "ADAPTIVE_EFFORT_MINILM_MODEL": "minilm-custom",
            "ADAPTIVE_EFFORT_METRICS_PATH": "/tmp/metrics.jsonl",
        }
    )
    assert settings.bge_m3_model == "bge-m3-custom"
    assert settings.minilm_model == "minilm-custom"
    assert settings.metrics_path == Path("/tmp/metrics.jsonl")


def test_ollama_settings():
    settings = load_settings(
        environ={
            "OLLAMA_HOST": "http://example.test:1234",
            "ADAPTIVE_EFFORT_OLLAMA_TIMEOUT": "2.5",
        }
    )
    assert settings.ollama_base_url == "http://example.test:1234"
    assert settings.ollama_timeout == 2.5
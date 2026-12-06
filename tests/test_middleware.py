import json

import adaptive_effort.middleware as middleware
from adaptive_effort.config import Settings
from adaptive_effort.middleware import (
    _history_before,
    extract_last_user_message,
    make_middleware,
)
from adaptive_effort.scoring import Score


class Recorder:
    backend = "fake"

    def __init__(self, score: Score):
        self.score = score
        self.calls = []

    def classify(self, message, history=None):
        self.calls.append((message, history))
        return self.score


def _settings(tmp_path, **kwargs):
    return Settings(metrics_path=tmp_path / "metrics.jsonl", **kwargs)


def test_extract_last_user_message():
    assert extract_last_user_message([]) == ""
    assert extract_last_user_message([{"role": "assistant", "content": "hi"}]) == ""
    assert (
        extract_last_user_message(
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "second"},
            ]
        )
        == "second"
    )
    assert (
        extract_last_user_message(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe this"},
                        {"type": "image_url", "image_url": "..."},
                    ],
                }
            ]
        )
        == "describe this"
    )
    assert (
        extract_last_user_message(
            [
                {
                    "role": "user",
                    "content": "[IMPORTANT: You are running as a scheduled cron job]\n\nDo the thing",
                }
            ]
        )
        == "Do the thing"
    )


def test_history_before_excludes_current_message():
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "four"},
        {"role": "user", "content": "five"},
    ]
    assert _history_before(messages, 10) == messages[:4]
    assert _history_before(messages, 1) == messages[:4][-1:]


def test_simple_message_gets_low(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {"model": "k3", "messages": [{"role": "user", "content": "привет"}]}
    result = middleware_fn(
        request=request,
        model="k3",
        api_mode="chat_completions",
        session_id="session-1",
    )
    assert result is not None
    assert result["request"]["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in result["request"]


def test_complex_message_gets_max(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {
        "model": "k3",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Implement and deploy a distributed microservice system. "
                    "Analyze trade-offs, optimize for scalability, handle concurrency."
                ),
            }
        ],
    }
    result = middleware_fn(
        request=request,
        model="k3",
        api_mode="chat_completions",
    )
    assert result is not None
    assert result["request"]["reasoning_effort"] == "max"


def test_request_is_deep_copied(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {"model": "k3", "messages": [{"role": "user", "content": "привет"}]}
    snapshot = json.loads(json.dumps(request))
    result = middleware_fn(request=request, model="k3", api_mode="chat_completions")
    assert request == snapshot
    assert result["request"] is not request


def test_unsupported_model_is_ignored(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {"model": "claude-sonnet-4", "messages": [{"role": "user", "content": "привет"}]}
    assert (
        middleware_fn(
            request=request,
            model="claude-sonnet-4",
            api_mode="chat_completions",
        )
        is None
    )


def test_non_chat_api_mode_is_ignored(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {"model": "k3", "messages": [{"role": "user", "content": "привет"}]}
    assert (
        middleware_fn(
            request=request,
            model="k3",
            api_mode="anthropic_messages",
        )
        is None
    )


def test_missing_user_message_is_ignored(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    assert (
        middleware_fn(
            request={"model": "k3", "messages": [{"role": "assistant", "content": "hi"}]},
            model="k3",
            api_mode="chat_completions",
        )
        is None
    )


def test_explicit_reasoning_config_is_respected(tmp_path, monkeypatch):
    monkeypatch.setattr(middleware, "_config_default_effort", lambda: None)
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {
        "model": "k3",
        "messages": [{"role": "user", "content": "привет"}],
        "reasoning_config": {"effort": "max"},
    }
    assert (
        middleware_fn(
            request=request,
            model="k3",
            api_mode="chat_completions",
        )
        is None
    )


def test_explicit_reasoning_disable_is_respected(tmp_path, monkeypatch):
    monkeypatch.setattr(middleware, "_config_default_effort", lambda: None)
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    request = {
        "model": "k3",
        "messages": [{"role": "user", "content": "привет"}],
        "reasoning_config": {"enabled": False},
    }
    assert (
        middleware_fn(
            request=request,
            model="k3",
            api_mode="chat_completions",
        )
        is None
    )


def test_respect_explicit_reasoning_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(middleware, "_config_default_effort", lambda: None)
    settings = _settings(
        tmp_path,
        metrics_enabled=False,
        respect_explicit_reasoning=False,
    )
    middleware_fn = make_middleware(settings)
    request = {
        "model": "k3",
        "messages": [{"role": "user", "content": "привет"}],
        "reasoning_config": {"effort": "max"},
    }
    result = middleware_fn(
        request=request,
        model="k3",
        api_mode="chat_completions",
    )
    assert result is not None
    assert result["request"]["extra_body"]["thinking"] == {"type": "disabled"}


def test_history_is_passed_to_classifier(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    recorder = Recorder(Score(score=0.5, effort="max", signals=["test"]))
    middleware_fn = make_middleware(settings, classifier=recorder)
    request = {
        "model": "k3",
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "second"},
        ],
    }
    middleware_fn(request=request, model="k3", api_mode="chat_completions")
    message, history = recorder.calls[0]
    assert message == "second"
    assert history == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
    ]


def test_metrics_are_written(tmp_path):
    settings = _settings(tmp_path)
    middleware_fn = make_middleware(settings)
    result = middleware_fn(
        request={"model": "k3", "messages": [{"role": "user", "content": "привет"}]},
        model="k3",
        api_mode="chat_completions",
        session_id="session-1",
    )
    assert result is not None
    lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["session_id"] == "session-1"
    assert entry["user_message"] == "привет"
    assert entry["effort"] == "low"
    assert entry["injected"] is True
    assert entry["model"] == "k3"


def test_metrics_can_hide_message_content(tmp_path):
    settings = _settings(tmp_path, log_message_content=False)
    middleware_fn = make_middleware(settings)
    middleware_fn(
        request={"model": "k3", "messages": [{"role": "user", "content": "привет"}]},
        model="k3",
        api_mode="chat_completions",
    )
    entry = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert entry["user_message"] == ""
    assert entry["log_message_content"] is False
    assert entry["msg_len"] == len("привет")


def test_metrics_can_be_disabled(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    middleware_fn = make_middleware(settings)
    middleware_fn(
        request={"model": "k3", "messages": [{"role": "user", "content": "привет"}]},
        model="k3",
        api_mode="chat_completions",
    )
    assert not (tmp_path / "metrics.jsonl").exists()
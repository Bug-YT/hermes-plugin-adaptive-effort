from adaptive_effort.config import Settings
from adaptive_effort.metrics import (
    read_decisions,
    recent_decisions,
    summarize,
    write_decision,
)


def _settings(tmp_path, **kwargs):
    return Settings(metrics_path=tmp_path / "metrics.jsonl", **kwargs)


def _write(settings, message, effort="low", score=0.1, backend="heuristic"):
    write_decision(
        settings,
        session_id="session-1",
        user_message=message,
        score=score,
        effort=effort,
        signals=["test signal"],
        model="k3",
        base_url="http://localhost",
        backend=backend,
    )


def test_write_and_read_roundtrip(tmp_path):
    settings = _settings(tmp_path)
    _write(settings, "first", "low", 0.1)
    _write(settings, "second", "high", 0.5)

    entries = read_decisions(settings.metrics_path)
    assert len(entries) == 2
    assert entries[0]["user_message"] == "first"
    assert entries[1]["user_message"] == "second"
    assert entries[0]["effort"] == "low"
    assert entries[1]["backend"] == "heuristic"


def test_recent_is_newest_first(tmp_path):
    settings = _settings(tmp_path)
    _write(settings, "first")
    _write(settings, "second")
    _write(settings, "third")

    recent = recent_decisions(settings.metrics_path, limit=2)
    assert [entry["user_message"] for entry in recent] == ["third", "second"]


def test_summarize_counts_and_bounds(tmp_path):
    settings = _settings(tmp_path)
    _write(settings, "low", "low", -0.1)
    _write(settings, "high", "high", 0.1)
    _write(settings, "max", "max", 0.5)

    summary = summarize(read_decisions(settings.metrics_path))
    assert summary["total"] == 3
    assert summary["efforts"] == {"low": 1, "high": 1, "max": 1}
    assert summary["avg_score"] == 0.1667
    assert summary["first"] == summary["last"] or summary["first"] <= summary["last"]


def test_summarize_empty(tmp_path):
    settings = _settings(tmp_path)
    assert summarize(read_decisions(settings.metrics_path)) == {"total": 0}


def test_limit_and_effort_filter(tmp_path):
    settings = _settings(tmp_path)
    for index in range(5):
        _write(settings, f"message-{index}", "low" if index % 2 == 0 else "high")

    assert len(read_decisions(settings.metrics_path, limit=2)) == 2
    assert len(read_decisions(settings.metrics_path, effort_filter="high")) == 2


def test_message_content_can_be_hidden(tmp_path):
    settings = _settings(tmp_path, log_message_content=False)
    _write(settings, "secret message")
    entry = read_decisions(settings.metrics_path)[0]
    assert entry["user_message"] == ""
    assert entry["log_message_content"] is False
    assert entry["msg_len"] == len("secret message")


def test_metrics_can_be_disabled(tmp_path):
    settings = _settings(tmp_path, metrics_enabled=False)
    _write(settings, "hello")
    assert not (tmp_path / "metrics.jsonl").exists()


def test_invalid_lines_are_skipped(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        '{"user_message": "valid"}\nnot json\n',
        encoding="utf-8",
    )
    entries = read_decisions(path)
    assert len(entries) == 1
    assert entries[0]["user_message"] == "valid"
import json

import analyze_metrics
from adaptive_effort.cli import main
from adaptive_effort.config import Settings
from adaptive_effort.metrics import write_decision


def _write_entry(path, message, effort="low", score=0.1):
    settings = Settings(metrics_path=path)
    write_decision(
        settings,
        session_id="s",
        user_message=message,
        score=score,
        effort=effort,
        signals=["test"],
        model="k3",
        base_url="",
    )


def test_cli_score(capsys):
    assert main(["score", "привет", "--backend", "heuristic"]) == 0
    output = capsys.readouterr().out
    assert "effort=low" in output
    assert "greeting" in output


def test_cli_score_json(capsys):
    assert main(["score", "what is docker?", "--backend", "heuristic", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["effort"] == "low"
    assert payload["backend"] == "heuristic"


def test_cli_models(capsys):
    assert main(["models"]) == 0
    assert "kimi" in capsys.readouterr().out


def test_cli_summary_empty(tmp_path, capsys):
    assert main(["summary", "--metrics-path", str(tmp_path / "missing.jsonl")]) == 0
    assert "Total decisions: 0" in capsys.readouterr().out


def test_cli_recent_newest_first(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    _write_entry(path, "first message")
    _write_entry(path, "second message")

    assert main(["recent", "--metrics-path", str(path), "--limit", "1"]) == 0
    output = capsys.readouterr().out
    assert "second message" in output
    assert "first message" not in output


def test_legacy_analyze_metrics_last_newest_first(tmp_path, monkeypatch, capsys):
    path = tmp_path / "metrics.jsonl"
    _write_entry(path, "first message")
    _write_entry(path, "second message")

    monkeypatch.setenv("ADAPTIVE_EFFORT_METRICS_PATH", str(path))
    monkeypatch.setattr("sys.argv", ["analyze_metrics.py", "--last", "1"])
    assert analyze_metrics.main() == 0
    output = capsys.readouterr().out
    assert "second message" in output
    assert "first message" not in output
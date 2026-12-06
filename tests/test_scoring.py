from adaptive_effort.scoring import ScoringPolicy, score_complexity


def test_greeting_is_low():
    result = score_complexity("привет")
    assert result.effort == "low"
    assert any("greeting" in signal for signal in result.signals)


def test_simple_question_is_low():
    result = score_complexity("what is docker?")
    assert result.effort == "low"


def test_complex_task_is_max():
    result = score_complexity(
        "Implement and deploy a distributed microservice system. "
        "Analyze trade-offs, optimize for scalability, handle concurrency."
    )
    assert result.effort == "max"
    assert result.score >= 0.15


def test_code_task_is_high_or_max():
    result = score_complexity(
        "Write a Python script that connects to a database, runs a SQL query, "
        "and returns results as JSON. Use docker for deployment."
    )
    assert result.effort in {"high", "max"}


def test_empty_message_is_low():
    result = score_complexity("   ")
    assert result.effort == "low"
    assert result.signals == ["empty message"]


def test_score_is_clamped():
    result = score_complexity("implement " * 100)
    assert -1.0 <= result.score <= 1.0


def test_history_context_boost():
    base = score_complexity("tell me about it")
    with_history = score_complexity(
        "tell me about it",
        [{"role": "user", "content": "implement a distributed microservice system"}],
    )
    assert "context: previous turn was complex" in with_history.signals
    assert with_history.score > base.score


def test_history_ignores_assistant_turns_for_context():
    result = score_complexity(
        "tell me about it",
        [
            {"role": "assistant", "content": "implement a distributed microservice system"},
            {"role": "user", "content": "hello"},
        ],
    )
    assert "context: previous turn was complex" not in result.signals


def test_policy_thresholds():
    policy = ScoringPolicy(low_below=-1.0, high_below=100.0)
    assert policy.effort_for(0.5) == "high"
    assert policy.effort_for(101.0) == "max"


def test_invalid_policy_rejects_inverted_thresholds():
    try:
        ScoringPolicy(low_below=0.5, high_below=0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_short_identifier_has_word_boundaries():
    from adaptive_effort.scoring.keywords import contains

    assert not contains("dictionary", "db")
    assert contains("use db", "db")
    assert not contains("apex", "api")
    assert contains("use the api", "api")
    # Longer stems still match inside normal words.
    assert contains("testing", "test")


def test_file_path_and_code_block_signals():
    result = score_complexity("Please edit /home/user/project/main.py and run it.")
    assert any("code" in signal for signal in result.signals)
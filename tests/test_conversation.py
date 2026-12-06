from adaptive_effort.conversation import combine_conversation
from adaptive_effort.middleware import extract_previous_user_messages
from adaptive_effort.scoring import Score, ScoringPolicy


def _score(effort: str, value: float = 0.0) -> Score:
    return Score(score=value, effort=effort, signals=[], backend="test")


def test_max_combination_raises_low_to_high():
    current = _score("low", -0.25)
    result = combine_conversation(
        current,
        [_score("high", 0.1)],
        mode="max",
        policy=ScoringPolicy(),
    )
    assert result.effort == "high"
    assert result.score == 0.0
    assert any(signal.startswith("conversation:") for signal in result.signals)


def test_max_never_lowers_the_current_message():
    current = _score("max", 0.5)
    assert (
        combine_conversation(current, [_score("low", -0.2)], mode="max") is current
    )


def test_weighted_uses_all_previous_messages_with_recency():
    current = _score("low", -0.25)
    previous = [_score("low"), _score("high"), _score("max")]
    result = combine_conversation(
        current,
        previous,
        mode="weighted",
        decay=0.75,
        policy=ScoringPolicy(),
    )
    # (2*1 + 1*0.75 + 0*0.5625) / 2.3125 = 1.189 -> high
    assert result.effort == "high"


def test_mean_one_max_raises_to_max():
    current = _score("low", -0.25)
    result = combine_conversation(
        current,
        [_score("max")],
        mode="mean",
        policy=ScoringPolicy(),
    )
    assert result.effort == "max"
    assert result.score == 0.15


def test_invalid_mode_falls_back_to_max():
    current = _score("low", -0.25)
    result = combine_conversation(
        current,
        [_score("max")],
        mode="not-a-mode",
        policy=ScoringPolicy(),
    )
    assert result.effort == "max"


def test_no_previous_returns_the_same_score():
    current = _score("low", -0.25)
    assert combine_conversation(current, []) is current


def test_extract_previous_user_messages_excludes_current_and_limits():
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": [{"type": "text", "text": "two"}]},
        {"role": "tool", "content": "tool output"},
        {"role": "user", "content": "three (current)"},
    ]
    assert extract_previous_user_messages(messages) == ["one", "two"]
    assert extract_previous_user_messages(messages, limit=1) == ["two"]
    assert extract_previous_user_messages(messages, cap=1) == ["two"]
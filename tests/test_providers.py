import pytest

from adaptive_effort.providers import apply_effort, detect_family, normalize_model, supported_families


DETECTION_CASES = [
    ("k3", "kimi"),
    ("kimi-for-coding", "kimi"),
    ("moonshot-v1-128k", "kimi"),
    ("glm-5.2", "glm52"),
    ("glm-5-2", "glm52"),
    ("glm-4.5", "glm45"),
    ("glm-4.6-flash", "glm45"),
    ("glm-4.7", "glm45"),
    ("glm-5.1", "glm45"),
    ("glm-5", "glm45"),
    ("gpt-5", "openai"),
    ("gpt-5-mini", "openai"),
    ("gpt-5.1", "openai"),
    ("o3", "openai"),
    ("o4-mini", "openai"),
    ("deepseek-v4-pro", "deepseek"),
    ("deepseek-r2", "deepseek"),
    ("deepseek-reasoner", "deepseek"),
    ("grok-4", "grok"),
    ("grok-4.5", "grok"),
    ("gemini-2.5-flash", "gemini25"),
    ("gemini-2.5-pro", "gemini25"),
    ("gemini-3-pro", "gemini3"),
    ("qwen3-235b-a22b", "qwen"),
    ("qwen-3-7b", "qwen"),
    ("qwen3p7-plus", "qwen"),
    ("llama-3", ""),
    ("mistral-large", ""),
    ("claude-sonnet-4", ""),
    ("deepseek-chat", ""),
]


@pytest.mark.parametrize("model,expected", DETECTION_CASES)
def test_detection(model, expected):
    assert detect_family(model) == expected


def test_normalization_strips_provider_and_alias():
    assert normalize_model("OpenAI/gpt-5-mini:free") == "gpt-5-mini"
    assert normalize_model("  GEMINI-3-PRO  ") == "gemini-3-pro"


def test_supported_families():
    assert "kimi" in supported_families()
    assert "gemini25" in supported_families()
    assert "claude" not in supported_families()


def test_kimi_mapping():
    kwargs = {}
    assert apply_effort(kwargs, "low", "k3") == "kimi"
    assert kwargs == {"extra_body": {"thinking": {"type": "disabled"}}}

    kwargs = {}
    apply_effort(kwargs, "high", "k3")
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["extra_body"]["thinking"] == {"type": "enabled"}


def test_glm52_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "glm-5.2")
    assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in kwargs

    kwargs = {}
    apply_effort(kwargs, "max", "glm-5.2")
    assert kwargs["reasoning_effort"] == "max"
    assert "thinking" not in kwargs.get("extra_body", {})


def test_glm45_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "glm-4.5")
    assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in kwargs

    kwargs = {}
    apply_effort(kwargs, "high", "glm-4.5")
    assert kwargs["extra_body"]["thinking"] == {"type": "enabled"}


def test_openai_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "gpt-5")
    assert kwargs["reasoning_effort"] == "minimal"

    kwargs = {}
    apply_effort(kwargs, "high", "gpt-5")
    assert kwargs["reasoning_effort"] == "medium"

    kwargs = {}
    apply_effort(kwargs, "max", "gpt-5")
    assert kwargs["reasoning_effort"] == "high"


def test_deepseek_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "deepseek-v4-pro")
    assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in kwargs

    kwargs = {}
    apply_effort(kwargs, "high", "deepseek-v4-pro")
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["extra_body"]["thinking"] == {"type": "enabled"}


def test_grok_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "grok-4")
    assert kwargs["extra_body"]["reasoning"] == {"enabled": True, "effort": "low"}

    kwargs = {}
    apply_effort(kwargs, "max", "grok-4")
    assert kwargs["extra_body"]["reasoning"] == {"enabled": True, "effort": "high"}


def test_gemini25_mapping_top_level():
    kwargs = {}
    apply_effort(kwargs, "low", "gemini-2.5-pro")
    assert kwargs["extra_body"]["thinking_config"] == {"thinkingBudget": 128}

    kwargs = {}
    apply_effort(kwargs, "max", "gemini-2.5-pro")
    assert kwargs["extra_body"]["thinking_config"] == {"thinkingBudget": 24576}


def test_gemini25_mapping_openai_compatible_nested():
    kwargs = {"extra_body": {"extra_body": {"google": {"existing": True}}}}
    apply_effort(kwargs, "high", "gemini-2.5-pro")
    google = kwargs["extra_body"]["extra_body"]["google"]
    assert google["thinking_config"] == {"thinkingBudget": 8192}
    assert google["existing"] is True
    assert "thinking_config" not in kwargs["extra_body"]


def test_gemini3_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "gemini-3-pro")
    assert kwargs["extra_body"]["thinking_config"] == {"thinkingLevel": "low"}

    kwargs = {}
    apply_effort(kwargs, "high", "gemini-3-pro")
    assert kwargs["extra_body"]["thinking_config"] == {"thinkingLevel": "medium"}

    kwargs = {}
    apply_effort(kwargs, "max", "gemini-3-pro")
    assert kwargs["extra_body"]["thinking_config"] == {"thinkingLevel": "high"}


def test_qwen_mapping():
    kwargs = {}
    apply_effort(kwargs, "low", "qwen3-235b")
    assert kwargs["extra_body"]["enable_thinking"] is False

    kwargs = {}
    apply_effort(kwargs, "max", "qwen3-235b")
    assert kwargs["extra_body"]["enable_thinking"] is True


def test_invalid_effort_and_unsupported_model():
    assert apply_effort({}, "urgent", "k3") is None
    assert apply_effort({}, "high", "claude-sonnet-4") is None
    assert apply_effort({}, "high", "") is None
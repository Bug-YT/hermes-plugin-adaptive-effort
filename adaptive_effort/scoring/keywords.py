"""Lexicons used by the heuristic complexity scorer.

The lists are deliberately plain data so they can be tuned without touching the
scoring rules.  Matching is mostly substring based; very short identifiers get
word boundaries so ``db`` does not fire inside ``dictionary``.
"""

from __future__ import annotations

import re
from typing import FrozenSet, Tuple

# ── Simple / chit-chat ───────────────────────────────────────────────────────

SIMPLE_GREETINGS: FrozenSet[str] = frozenset(
    {
        # Russian
        "привет", "здравствуй", "здравствуйте", "добрый", "доброе", "доброй",
        "спасибо", "благодарю", "ок", "окей", "да", "нет", "ну", "ага",
        "пока", "до свидания", "хорошо", "понятно", "ясно",
        # English
        "hi", "hello", "hey", "yo", "sup", "hola", "thanks", "thank you",
        "thx", "ty", "ok", "okay", "yes", "no", "bye", "goodbye", "see you",
        "got it", "understood", "cool", "nice",
    }
)

SIMPLE_INDICATORS: Tuple[str, ...] = (
    # Russian
    "что такое", "как называется", "скажи", "расскажи", "переведи",
    "проверь", "посмотри", "покажи", "сколько", "когда", "где", "кто",
    "можешь ли", "не мог бы", "есть ли", "какой", "какая", "какое",
    # English
    "what is", "what's", "define", "explain", "tell me", "show me",
    "translate", "convert", "how many", "how much", "when is", "where is",
    "can you", "could you", "is there", "which", "who is",
)

# ── Code presence (syntax + toolchain vocabulary) ────────────────────────────

CODE_SYNTAX: Tuple[str, ...] = (
    # Programming constructs
    "def ", "class ", "function", "import ", "from ", "return ",
    "async ", "await ", "yield ", "lambda ", "try:", "except",
    "if __name__", "print(", "console.log", "fmt.Println", "echo ",
)

CODE_TERMS: Tuple[str, ...] = (
    # Languages and runtimes
    "python", "javascript", "typescript", "rust", "golang", "java",
    "bash", "shell", "script", "terminal", "ssh", "linux",
    # Toolchain / infrastructure
    "api", "database", "db", "sql", "query", "migration",
    "docker", "kubernetes", "k8s", "container", "image", "pod",
    "git ", "commit", "push", "pull", "merge", "rebase", "branch",
    "nginx", "apache", "redis", "postgres", "mongodb", "kafka",
    "http", "https", "tcp", "udp", "dns", "ssl", "tls",
    "jwt", "oauth", "token", "auth", "credential", "secret",
    # Russian
    "функция", "класс", "метод", "переменная", "цикл", "массив",
    "алгоритм", "структура данных", "база данных", "запрос",
    "рефактор", "дебаг", "отладк", "тест", "юнит-тест",
)

# ── Reasoning / analysis markers ─────────────────────────────────────────────

REASONING_MARKERS: Tuple[str, ...] = (
    # Russian
    "почему", "зачем", "объясни почему", "разберись", "проанализируй",
    "сравни", "в чём разница", "какой лучше", "плюсы и минусы",
    "пошагово", "шаг за шагом", "разложи", "детально",
    "оптимизируй", "улучши", "перепиши", "рефактори",
    "архитектур", "паттерн", "дизайн", "проектирован",
    "race condition", "thread safety", "потокобезопасн",
    "edge case", "граничн", "производительн", "масштабируем",
    # English
    "step by step", "think through", "analyze", "explain why",
    "compare", "difference between", "pros and cons", "trade-off",
    "optimize", "improve", "rewrite", "refactor",
    "architecture", "design pattern", "system design",
    "concurrency", "parallelism", "thread safety",
    "edge case", "boundary condition", "scalab", "performance",
    "debug", "troubleshoot", "root cause",
)

# ── Sequential / multi-step phrasing ──────────────────────────────────────────

MULTI_STEP_PATTERNS: Tuple[str, ...] = (
    # Russian
    "сначала", "потом", "затем", "после этого", "в конце",
    "первый", "второй", "третий", "шаг 1", "шаг 2", "шаг 3",
    "во-первых", "во-вторых", "в-третьих",
    # English
    "first", "then", "next", "after that", "finally",
    "step 1", "step 2", "step 3", "firstly", "secondly", "thirdly",
)

# ── Explicit complex-task verbs ───────────────────────────────────────────────

COMPLEX_INDICATORS: Tuple[str, ...] = (
    # Russian
    "реализуй", "создай", "напиши код", "напиши скрипт", "напиши cli",
    "сделай проект", "создай систему", "разработай",
    "миграция", "мигрируй", "перепиши с нуля",
    "интеграция", "интегрируй", "подключи",
    "развёртывание", "деплой", "deploy",
    "спроектируй", "спроектируйте", "запрограммируй",
    # English
    "implement", "create", "build", "write code", "write a script",
    "develop", "architect", "design a system",
    "migrate", "rewrite from scratch",
    "integrate", "deploy", "rollout",
    "microservice", "distributed system", "event-driven",
)

# ── Higher-level technical vocabulary (dimension 4) ───────────────────────────

TECHNICAL_TERMS: Tuple[str, ...] = (
    "architecture", "architectural", "distributed system", "microservice",
    "event-driven", "scalab", "performance", "concurrency", "parallelism",
    "thread safety", "race condition", "cache", "caching", "latency",
    "throughput", "security", "encrypt", "authentication", "authorization",
    "data model", "schema", "api design", "system design", "design pattern",
    "observability", "monitoring", "resilience", "fault tolerance",
    # Russian
    "архитектур", "масштабируем", "производительн", "конкурентн",
    "параллельн", "потокобезопасн", "безопасн", "шифр",
    "аутентификац", "авторизац",
)

_CODE_BLOCK_RE = re.compile(r"```")
_FILE_PATH_RE = re.compile(r"(?<![\w/])(?:/[\w.-]+){2,}")
_QUESTION_MARK_RE = re.compile(r"\?")


def has_code_block(text: str) -> bool:
    return bool(_CODE_BLOCK_RE.search(text))


def has_file_path(text: str) -> bool:
    return bool(_FILE_PATH_RE.search(text))


def question_count(text: str) -> int:
    return len(_QUESTION_MARK_RE.findall(text))


def contains(text: str, term: str) -> bool:
    """Substring match with short-identifier protection.

    ``db`` should match ``use db`` but not ``dictionary``; ``test`` should still
    match ``testing`` because it is a long, unambiguous stem.
    """
    term = term.lower()
    if not term:
        return False
    if len(term) <= 3 and term.isalnum():
        return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None
    return term in text
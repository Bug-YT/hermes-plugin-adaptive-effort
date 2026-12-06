"""Command-line helpers for tuning and inspecting adaptive effort."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

from .classification import build_classifier
from .config import load_settings
from .metrics import read_decisions, recent_decisions, summarize
from .providers import supported_families
from .scoring import format_score_log


def _settings_with_overrides(args: argparse.Namespace):
    settings = load_settings()
    backend = getattr(args, "backend", None)
    if backend:
        settings = replace(settings, backend=backend)
    metrics_path = getattr(args, "metrics_path", None)
    if metrics_path:
        settings = replace(
            settings,
            metrics_path=Path(metrics_path).expanduser(),
        )
    return settings


def _cmd_score(args: argparse.Namespace) -> int:
    settings = _settings_with_overrides(args)
    score = build_classifier(settings).classify(args.text)
    if args.json:
        print(
            json.dumps(
                {
                    "text": args.text,
                    "score": score.score,
                    "effort": score.effort,
                    "backend": score.backend,
                    "signals": score.signals,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(format_score_log(score))
        if score.signals:
            print("signals: " + ", ".join(score.signals))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    settings = _settings_with_overrides(args)
    entries = read_decisions(settings.metrics_path)
    summary = summarize(entries)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    print(f"Total decisions: {summary.get('total', 0)}")
    if not summary.get("total"):
        return 0
    print(f"First: {summary.get('first')}")
    print(f"Last:  {summary.get('last')}")
    print(f"Average score: {summary['avg_score']:+.3f}")
    for effort in ("low", "high", "max"):
        count = summary["efforts"].get(effort, 0)
        pct = 100 * count / summary["total"]
        bar = "█" * int(pct / 2)
        print(f"  {effort:>4}: {count:>5} ({pct:5.1f}%) {bar}")
    return 0


def _cmd_recent(args: argparse.Namespace) -> int:
    settings = _settings_with_overrides(args)
    entries = recent_decisions(settings.metrics_path, limit=args.limit)
    if args.effort:
        entries = [entry for entry in entries if entry.get("effort") == args.effort]
    if not entries:
        print("No decisions recorded yet.")
        return 0
    for entry in entries:
        message = entry.get("user_message") or "(content not logged)"
        if len(message) > 100:
            message = message[:97] + "..."
        print(
            f"[{str(entry.get('iso', ''))[:19]}] {entry.get('effort', '?'):>4} "
            f"score={float(entry.get('score', 0.0)):+.3f} | {message}"
        )
        signals = entry.get("signals") or []
        if signals:
            print(f"  signals: {', '.join(map(str, signals[:4]))}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    print("Supported model families:")
    for family in supported_families():
        print(f"  {family}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive-effort",
        description="Inspect and test adaptive reasoning effort.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="score a single message")
    score.add_argument("text", help="message to classify")
    score.add_argument("--backend", choices=("auto", "bge_m3", "minilm", "heuristic"))
    score.add_argument("--metrics-path")
    score.add_argument("--json", action="store_true")
    score.set_defaults(func=_cmd_score)

    summary = subparsers.add_parser("summary", help="show routing statistics")
    summary.add_argument("--metrics-path")
    summary.add_argument("--json", action="store_true")
    summary.set_defaults(func=_cmd_summary)

    recent = subparsers.add_parser("recent", help="show recent routing decisions")
    recent.add_argument("--limit", type=int, default=20)
    recent.add_argument("--effort", choices=("low", "high", "max"))
    recent.add_argument("--metrics-path")
    recent.set_defaults(func=_cmd_recent)

    models = subparsers.add_parser("models", help="list supported model families")
    models.set_defaults(func=_cmd_models)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
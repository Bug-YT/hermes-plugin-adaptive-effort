#!/usr/bin/env python3
"""Backwards-compatible wrapper around the new adaptive-effort CLI.

Usage:
  python3 analyze_metrics.py              # summary
  python3 analyze_metrics.py --last 20    # newest 20
  python3 analyze_metrics.py --effort max # filter by effort
  python3 analyze_metrics.py --dist       # distribution by effort
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from adaptive_effort.config import load_settings
from adaptive_effort.metrics import read_decisions, summarize


def _print_entries(entries) -> None:
    for entry in entries:
        message = entry.get("user_message") or "(content not logged)"
        if len(message) > 60:
            message = message[:57] + "..."
        signals = ", ".join(map(str, (entry.get("signals") or [])[:4]))
        print(
            f"[{str(entry.get('iso', ''))[:19]}] {entry.get('effort', '?'):>4} "
            f"score={float(entry.get('score', 0.0)):+.3f} | {message}"
        )
        if signals:
            print(f"  signals: {signals}")


def _print_distribution(entries) -> None:
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry.get("effort", "unknown")].append(float(entry.get("score", 0.0)))
    print("Score distribution by effort:")
    for effort in ("low", "high", "max", "unknown"):
        scores = grouped.get(effort, [])
        if not scores:
            print(f"  {effort:>4}: no data")
            continue
        print(
            f"  {effort:>4}: n={len(scores):>4} "
            f"avg={sum(scores) / len(scores):+.3f} "
            f"min={min(scores):+.3f} max={max(scores):+.3f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze adaptive-effort metrics")
    parser.add_argument("--last", type=int, help="Show the newest N entries")
    parser.add_argument("--effort", choices=["low", "high", "max"], help="Filter by effort")
    parser.add_argument("--dist", action="store_true", help="Show score distribution by effort")
    args = parser.parse_args()

    settings = load_settings()
    entries = read_decisions(settings.metrics_path)

    if args.last is not None:
        _print_entries(entries[-args.last:][::-1] if args.last > 0 else [])
    elif args.effort:
        _print_entries([entry for entry in entries if entry.get("effort") == args.effort])
    elif args.dist:
        _print_distribution(entries)
    else:
        summary = summarize(entries)
        print(f"Total decisions: {summary.get('total', 0)}")
        for effort in ("low", "high", "max"):
            count = summary.get("efforts", {}).get(effort, 0)
            print(f"  {effort:>4}: {count}")
        if summary.get("total"):
            print(f"Average score: {summary['avg_score']:+.3f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
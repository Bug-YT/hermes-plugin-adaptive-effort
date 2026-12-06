"""Hermes plugin entry point for adaptive-effort.

Hermes imports this module as ``hermes_plugins.<slug>`` and calls :func:`register`.
The implementation lives in the :mod:`adaptive_effort` package so it can be
imported, tested and reused independently.  The path bootstrap also lets the
module be imported directly by test runners/tools that load this file as a
top-level module (the directory name itself is not a valid Python identifier).
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from adaptive_effort import classify, register, score_message  # noqa: E402

__all__ = ["classify", "register", "score_message"]
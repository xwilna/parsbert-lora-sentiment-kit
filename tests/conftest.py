"""Shared pytest configuration.

Adds ``src/`` to ``sys.path`` when the package is not installed, so
``pytest`` works from a fresh clone without ``pip install -e .``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

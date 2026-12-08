"""Detect hedging and over-confidence language."""

from __future__ import annotations

import re

from hallucination_verifier.lexicon import HEDGES, OVERCONFIDENCE

_HEDGE_RE = re.compile(r"\b(?:" + "|".join(re.escape(h) for h in HEDGES) + r")\b", re.IGNORECASE)
_CONF_RE = re.compile(
    r"(?:\b|^)(?:" + "|".join(re.escape(h) for h in OVERCONFIDENCE) + r")(?:\b|$)", re.IGNORECASE
)


def find_hedges(text: str) -> list[str]:
    return [m.group(0).lower() for m in _HEDGE_RE.finditer(text)]


def find_overconfidence(text: str) -> list[str]:
    return [m.group(0).lower() for m in _CONF_RE.finditer(text)]


def is_hedged(text: str) -> bool:
    return bool(_HEDGE_RE.search(text))

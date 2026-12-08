"""Offline lexical NLI backend."""

from __future__ import annotations

from collections.abc import Sequence

from hallucination_verifier.lexical import lexical_nli
from hallucination_verifier.types import NLIResult


class LexicalNLI:
    """Deterministic, dependency-free NLI approximation (see :mod:`hallucination_verifier.lexical`)."""

    name = "lexical"

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        return [lexical_nli(p, h) for p, h in pairs]

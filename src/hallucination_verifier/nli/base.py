"""Backend protocol."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from hallucination_verifier.types import NLIResult


@runtime_checkable
class NLIBackend(Protocol):
    """Anything that scores (premise, hypothesis) pairs."""

    name: str

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        """Return one :class:`NLIResult` per ``(premise, hypothesis)`` pair."""
        ...

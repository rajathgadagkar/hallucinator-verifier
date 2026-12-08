"""Pluggable natural language inference backends.

Every backend maps ``(premise, hypothesis)`` pairs to :class:`NLIResult`
objects. Use :func:`get_backend` to construct one by name:

* ``"lexical"`` (alias ``"heuristic"``) - offline, zero-dependency, default
* ``"transformer"`` - any Hugging Face sequence-classification NLI model
* ``"llm"`` (alias ``"judge"``) - LLM-as-a-judge over an OpenAI-compatible API
* ``"ensemble"`` - weighted combination of several backends
"""

from __future__ import annotations

from typing import Any

from hallucination_verifier.nli.base import NLIBackend
from hallucination_verifier.nli.ensemble import EnsembleNLI
from hallucination_verifier.nli.lexical import LexicalNLI

__all__ = ["NLIBackend", "LexicalNLI", "EnsembleNLI", "get_backend", "available_backends"]


def available_backends() -> list[str]:
    return ["lexical", "transformer", "llm", "ensemble"]


def get_backend(name: str | NLIBackend = "lexical", **options: Any) -> NLIBackend:
    """Instantiate an NLI backend by name."""
    if not isinstance(name, str):
        return name
    key = name.lower().strip()
    if key in ("lexical", "heuristic", "offline"):
        return LexicalNLI()
    if key in ("transformer", "transformers", "hf", "deberta"):
        from hallucination_verifier.nli.transformer import TransformerNLI

        return TransformerNLI(**options)
    if key in ("llm", "judge", "openai"):
        from hallucination_verifier.nli.judge import LLMJudgeNLI

        return LLMJudgeNLI(**options)
    if key == "ensemble":
        members = options.pop("members", ["lexical", "transformer"])
        weights = options.pop("weights", None)
        backends = [get_backend(m, **options.get(m, {})) if isinstance(m, str) else m for m in members]
        return EnsembleNLI(backends, weights=weights)
    raise ValueError(f"Unknown NLI backend {name!r}. Choose from {available_backends()}.")

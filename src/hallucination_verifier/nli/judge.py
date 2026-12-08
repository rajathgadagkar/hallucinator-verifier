"""LLM-as-a-judge NLI backend."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from hallucination_verifier.llm import ChatClient
from hallucination_verifier.types import NLIResult

SYSTEM_PROMPT = """You are a meticulous fact-checker. Decide whether the EVIDENCE supports the CLAIM.
Answer with JSON only:
{"label": "supported" | "contradicted" | "unverifiable", "confidence": <0..1>, "rationale": "<one sentence>"}
- "supported": the evidence explicitly states or directly implies the claim.
- "contradicted": the evidence states something incompatible (wrong number, date, name, negation, etc.).
- "unverifiable": the evidence does not contain enough information.
Use only the evidence, never outside knowledge."""


class LLMJudgeNLI:
    """Ask an LLM (any OpenAI-compatible endpoint) to judge each pair."""

    name = "llm"

    def __init__(self, client: ChatClient | None = None, max_workers: int = 4, **client_options: Any) -> None:
        self.client = client or ChatClient(**client_options)
        self.max_workers = max_workers
        self.name = f"llm:{self.client.model}"

    def _judge(self, pair: tuple[str, str]) -> NLIResult:
        premise, hypothesis = pair
        try:
            data = self.client.complete_json(SYSTEM_PROMPT, f"EVIDENCE:\n{premise}\n\nCLAIM:\n{hypothesis}")
        except Exception as exc:  # noqa: BLE001 - never crash a pipeline on a judge failure
            return NLIResult(0.0, 1.0, 0.0, [f"llm judge error: {exc}"])
        label = str(data.get("label", "unverifiable")).lower() if isinstance(data, dict) else "unverifiable"
        try:
            conf = float(data.get("confidence", 0.8)) if isinstance(data, dict) else 0.5
        except (TypeError, ValueError):
            conf = 0.8
        conf = max(0.34, min(1.0, conf))
        rest = (1.0 - conf) / 2
        rationale = str(data.get("rationale", "")) if isinstance(data, dict) else ""
        reasons = [f"llm: {rationale}"] if rationale else []
        if label.startswith("support") or label.startswith("entail"):
            return NLIResult(conf, rest, rest, reasons)
        if label.startswith("contra") or label.startswith("refut"):
            return NLIResult(rest, rest, conf, reasons)
        return NLIResult(rest, conf, rest, reasons)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        if len(pairs) <= 1 or self.max_workers <= 1:
            return [self._judge(p) for p in pairs]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._judge, pairs))

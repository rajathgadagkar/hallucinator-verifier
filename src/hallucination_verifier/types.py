"""Core data model used throughout hallucination_verifier.

All result objects are plain dataclasses so the core library has no runtime
dependencies. Every object can be converted to JSON-serialisable dictionaries
with :meth:`to_dict`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Label(str, Enum):
    """Verdict for a single claim."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@dataclass
class Claim:
    """An atomic, independently verifiable statement extracted from a text."""

    text: str
    start: int
    end: int
    index: int = 0
    sentence: str = ""
    original: str | None = None
    citations: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "original": self.original,
            "start": self.start,
            "end": self.end,
            "sentence": self.sentence,
            "citations": list(self.citations),
        }


@dataclass
class Evidence:
    """A passage retrieved from the reference material."""

    text: str
    source: int
    start: int
    end: int
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "start": self.start,
            "end": self.end,
            "score": round(self.score, 4),
        }


@dataclass
class NLIResult:
    """Three-way natural language inference probabilities."""

    entailment: float
    neutral: float
    contradiction: float
    reasons: list[str] = field(default_factory=list)

    @property
    def label(self) -> Label:
        if self.contradiction >= 0.5 or (
            self.contradiction > self.entailment and self.contradiction >= self.neutral
        ):
            return Label.CONTRADICTED
        if self.entailment >= 0.5 and self.entailment >= self.neutral:
            return Label.SUPPORTED
        return Label.UNVERIFIABLE

    def normalized(self) -> NLIResult:
        e, n, c = (max(0.0, float(v)) for v in (self.entailment, self.neutral, self.contradiction))
        total = e + n + c
        if total <= 0:
            return NLIResult(0.0, 1.0, 0.0, list(self.reasons))
        return NLIResult(e / total, n / total, c / total, list(self.reasons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entailment": round(self.entailment, 4),
            "neutral": round(self.neutral, 4),
            "contradiction": round(self.contradiction, 4),
            "label": self.label.value,
            "reasons": list(self.reasons),
        }


@dataclass
class ClaimResult:
    """Verification outcome for one claim."""

    claim: Claim
    label: Label
    score: float
    evidence: list[Evidence] = field(default_factory=list)
    nli: NLIResult | None = None
    signals: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    citation_status: str | None = None
    hedged: bool = False

    def is_hallucinated(self, threshold: float = 0.5) -> bool:
        return self.score >= threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "label": self.label.value,
            "score": round(self.score, 4),
            "evidence": [e.to_dict() for e in self.evidence],
            "nli": self.nli.to_dict() if self.nli else None,
            "signals": {k: round(v, 4) for k, v in self.signals.items()},
            "reasons": list(self.reasons),
            "citation_status": self.citation_status,
            "hedged": self.hedged,
        }


@dataclass
class CoverageResult:
    """How much of the reference evidence a response actually conveys."""

    coverage: float
    omission_risk: float
    covered: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage": round(self.coverage, 4),
            "omission_risk": round(self.omission_risk, 4),
            "covered": list(self.covered),
            "missing": list(self.missing),
        }


@dataclass
class CitationSummary:
    """ALCE-style citation quality metrics."""

    citation_recall: float
    citation_precision: float
    cited_claims: int
    total_claims: int
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_recall": round(self.citation_recall, 4),
            "citation_precision": round(self.citation_precision, 4),
            "cited_claims": self.cited_claims,
            "total_claims": self.total_claims,
            "issues": list(self.issues),
        }


@dataclass
class DetectionReport:
    """Full result of running the detector on a response."""

    text: str
    claims: list[ClaimResult]
    score: float
    threshold: float
    modes: list[str] = field(default_factory=list)
    coverage: CoverageResult | None = None
    citations: CitationSummary | None = None
    hedge_ratio: float = 0.0
    elapsed_ms: float = 0.0
    backend: str = ""

    @property
    def flagged(self) -> list[ClaimResult]:
        return [c for c in self.claims if c.score >= self.threshold]

    @property
    def is_hallucinated(self) -> bool:
        return bool(self.flagged)

    @property
    def hallucination_rate(self) -> float:
        return len(self.flagged) / len(self.claims) if self.claims else 0.0

    @property
    def counts(self) -> dict[str, int]:
        out = {label.value: 0 for label in Label}
        for c in self.claims:
            out[c.label.value] += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "is_hallucinated": self.is_hallucinated,
            "hallucination_rate": round(self.hallucination_rate, 4),
            "threshold": self.threshold,
            "counts": self.counts,
            "modes": list(self.modes),
            "backend": self.backend,
            "hedge_ratio": round(self.hedge_ratio, 4),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "coverage": self.coverage.to_dict() if self.coverage else None,
            "citations": self.citations.to_dict() if self.citations else None,
            "claims": [c.to_dict() for c in self.claims],
            "text": self.text,
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        from hallucination_verifier.report import render_markdown

        return render_markdown(self)

    def to_html(self) -> str:
        from hallucination_verifier.report import render_html

        return render_html(self)

    def to_text(self, color: bool = False) -> str:
        from hallucination_verifier.report import render_text

        return render_text(self, color=color)

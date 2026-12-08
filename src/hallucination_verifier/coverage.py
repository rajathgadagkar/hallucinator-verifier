"""Coverage / omission analysis.

Fabrication is only one failure mode. A response can be entirely true and
still misleading because it *omits* key facts (selective truth, sycophantic
omission). Coverage measures the importance-weighted fraction of reference
facts that the response conveys.
"""

from __future__ import annotations

from collections.abc import Sequence

from hallucination_verifier.lexical import analyze, coverage
from hallucination_verifier.nli.base import NLIBackend
from hallucination_verifier.text import split_sentences
from hallucination_verifier.types import CoverageResult


def _units(evidence: Sequence[str] | str) -> list[str]:
    docs = [evidence] if isinstance(evidence, str) else list(evidence)
    units: list[str] = []
    for d in docs:
        units.extend(s.text for s in split_sentences(d) if len(s.text.split()) >= 3)
    return units


def _importance(unit: str) -> float:
    a = analyze(unit)
    return 1.0 + 0.5 * len(a.numbers) + 0.5 * len(a.entities)


def coverage_score(
    response: str,
    evidence: Sequence[str] | str,
    backend: NLIBackend | None = None,
    threshold: float = 0.5,
) -> CoverageResult:
    """Compute how much of ``evidence`` is conveyed by ``response``.

    A reference fact counts as covered if the response entails it (when a
    backend is given) or lexically covers most of its content.
    """
    units = _units(evidence)
    if not units or not response.strip():
        return CoverageResult(coverage=0.0 if units else 1.0, omission_risk=1.0 if units else 0.0, missing=units)
    resp = analyze(response)
    entail: list[float] = [0.0] * len(units)
    if backend is not None:
        entail = [r.entailment for r in backend.predict([(response, u) for u in units])]
    covered: list[str] = []
    missing: list[str] = []
    got = 0.0
    total = 0.0
    for unit, e in zip(units, entail):
        w = _importance(unit)
        lex, _ = coverage(analyze(unit), resp.stems)
        score = max(e, lex if lex >= 0.6 else 0.0)
        total += w
        if score >= threshold:
            got += w
            covered.append(unit)
        else:
            missing.append(unit)
    cov = got / total if total else 1.0
    return CoverageResult(coverage=cov, omission_risk=1.0 - cov, covered=covered, missing=missing)


def omission_risk(response: str, evidence: Sequence[str] | str, backend: NLIBackend | None = None) -> float:
    """Shortcut for ``1 - coverage``."""
    return coverage_score(response, evidence, backend).omission_risk

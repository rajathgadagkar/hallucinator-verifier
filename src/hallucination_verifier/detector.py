"""High-level detection pipeline."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from hallucination_verifier.calibration import Calibrator
from hallucination_verifier.claims import ClaimExtractor, LLMExtractor, RuleBasedExtractor
from hallucination_verifier.coverage import coverage_score
from hallucination_verifier.hedging import is_hedged
from hallucination_verifier.lexical import analyze, best_window, coverage, find_conflicts
from hallucination_verifier.nli import get_backend
from hallucination_verifier.nli.base import NLIBackend
from hallucination_verifier.retrieval import HybridRetriever
from hallucination_verifier.selfcheck import selfcheck
from hallucination_verifier.types import (
    CitationSummary,
    Claim,
    ClaimResult,
    DetectionReport,
    Evidence,
    Label,
    NLIResult,
)

AGGREGATIONS = ("mean", "max", "mean_max", "noisy_or", "fraction")


@dataclass
class DetectorConfig:
    """All tunable knobs of the pipeline. Serialisable to/from JSON or TOML."""

    backend: str = "lexical"
    backend_options: dict[str, Any] = field(default_factory=dict)
    extractor: str = "rules"
    top_k: int = 3
    chunk_window: int = 3
    chunk_stride: int = 2
    dense_model: str | None = None
    threshold: float = 0.5
    aggregation: str = "mean_max"
    unverifiable_weight: float = 0.8
    fact_checks: bool = True
    selfcheck_method: str = "hybrid"
    grounded_weight: float = 0.6
    selfcheck_weight: float = 0.4
    split_compound: bool = True
    resolve_pronouns: bool = True
    min_claim_words: int = 3
    calibration: str | None = None
    check_citations: bool = True
    compute_coverage: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectorConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | Path) -> DetectorConfig:
        p = Path(path)
        if p.suffix == ".toml":
            try:
                import tomllib

                loads = tomllib.loads
            except ModuleNotFoundError:  # pragma: no cover - python 3.10
                import tomli

                loads = tomli.loads
            data = loads(p.read_text())
            data = data.get("tool", {}).get("hallucination_verifier", data)
        else:
            data = json.loads(p.read_text())
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate(scores: Sequence[float], method: str = "mean_max", threshold: float = 0.5) -> float:
    """Collapse per-claim hallucination scores into a response-level score."""
    if not scores:
        return 0.0
    if method == "mean":
        return sum(scores) / len(scores)
    if method == "max":
        return max(scores)
    if method == "mean_max":
        return 0.5 * (sum(scores) / len(scores) + max(scores))
    if method == "noisy_or":
        p = 1.0
        for s in scores:
            p *= 1.0 - s
        return 1.0 - p
    if method == "fraction":
        return sum(1 for s in scores if s >= threshold) / len(scores)
    raise ValueError(f"Unknown aggregation {method!r}; choose from {AGGREGATIONS}")


def _as_docs(x: str | Sequence[str] | None) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x] if x.strip() else []
    return [d for d in x if d and d.strip()]


class Detector:
    """Claim-level hallucination detector.

    Combine any of the following signals in a single call:

    * ``context``: reference documents -> retrieval + NLI grounding
    * ``sources``: numbered sources -> grounding + citation verification
    * ``samples``: alternative generations -> self-consistency (no reference needed)
    * ``evidence``: facts the answer should contain -> coverage / omission risk
    """

    def __init__(
        self,
        config: DetectorConfig | None = None,
        backend: NLIBackend | None = None,
        extractor: ClaimExtractor | None = None,
        **overrides: Any,
    ) -> None:
        cfg = config or DetectorConfig()
        if overrides:
            cfg = DetectorConfig.from_dict({**cfg.to_dict(), **overrides})
        if cfg.aggregation not in AGGREGATIONS:
            raise ValueError(f"Unknown aggregation {cfg.aggregation!r}")
        self.config = cfg
        self.backend: NLIBackend = backend or get_backend(cfg.backend, **cfg.backend_options)
        if extractor is not None:
            self.extractor: ClaimExtractor = extractor
        elif cfg.extractor == "llm":
            self.extractor = LLMExtractor()
        else:
            self.extractor = RuleBasedExtractor(cfg.split_compound, cfg.resolve_pronouns, cfg.min_claim_words)
        self.calibrator: Calibrator | None = Calibrator.load(cfg.calibration) if cfg.calibration else None

    # ------------------------------------------------------------------ API

    def extract(self, text: str) -> list[Claim]:
        return self.extractor.extract(text)

    def verify(self, claim: str, context: str | Sequence[str]) -> ClaimResult:
        """Verify a single claim (no extraction) against reference context."""
        c = Claim(text=claim, start=0, end=len(claim), sentence=claim)
        retriever = self._retriever(_as_docs(context))
        return self._ground([c], retriever)[0]

    def detect(
        self,
        text: str,
        context: str | Sequence[str] | None = None,
        samples: Sequence[str] | None = None,
        sources: Sequence[str] | None = None,
        evidence: str | Sequence[str] | None = None,
    ) -> DetectionReport:
        t0 = time.perf_counter()
        cfg = self.config
        claims = self.extract(text)
        src_docs = _as_docs(sources) if sources is not None else []
        ctx_docs = _as_docs(context)
        docs = src_docs + ctx_docs
        modes: list[str] = []

        results: list[ClaimResult]
        if docs:
            modes.append("grounded")
            retriever = self._retriever(docs)
            results = self._ground(claims, retriever)
        else:
            results = [
                ClaimResult(c, Label.UNVERIFIABLE, 0.5, reasons=["no reference context provided"]) for c in claims
            ]

        if samples:
            modes.append("selfcheck")
            sc = selfcheck(claims, list(samples), self.backend, method=cfg.selfcheck_method)
            for r, s in zip(results, sc):
                r.signals["selfcheck"] = s
                if docs:
                    w_g, w_s = cfg.grounded_weight, cfg.selfcheck_weight
                    r.score = (w_g * r.score + w_s * s) / (w_g + w_s)
                else:
                    r.score = s
                    r.reasons = (
                        [f"inconsistent with {len(samples)} sampled responses"] if s >= cfg.threshold else []
                    )
                    r.label = Label.SUPPORTED if s < cfg.threshold else Label.UNVERIFIABLE

        citation_summary = None
        if src_docs and cfg.check_citations:
            modes.append("citations")
            citation_summary = self._check_citations(results, src_docs, self._retriever(docs))

        cov = None
        evidence_docs = _as_docs(evidence) or (docs if cfg.compute_coverage else [])
        if evidence_docs:
            modes.append("coverage")
            cov = coverage_score(text, evidence_docs, self.backend)

        for r in results:
            r.hedged = is_hedged(r.claim.sentence or r.claim.text)
            if self.calibrator is not None:
                r.signals["raw_score"] = r.score
                r.score = self.calibrator(r.score)
            r.score = max(0.0, min(1.0, r.score))

        scores = [r.score for r in results]
        return DetectionReport(
            text=text,
            claims=results,
            score=aggregate(scores, cfg.aggregation, cfg.threshold),
            threshold=cfg.threshold,
            modes=modes or ["extraction"],
            coverage=cov,
            citations=citation_summary,
            hedge_ratio=(sum(r.hedged for r in results) / len(results)) if results else 0.0,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            backend=self.backend.name,
        )

    def detect_batch(self, items: Iterable[dict[str, Any]]) -> list[DetectionReport]:
        """Run :meth:`detect` over dicts with keys ``text`` (+ optional detect kwargs)."""
        return [self.detect(**item) for item in items]

    # ------------------------------------------------------------ internals

    def _retriever(self, docs: list[str]) -> HybridRetriever:
        cfg = self.config
        return HybridRetriever(docs, window=cfg.chunk_window, stride=cfg.chunk_stride, dense_model=cfg.dense_model)

    def _score(self, nli: NLIResult) -> float:
        return nli.contradiction + self.config.unverifiable_weight * nli.neutral

    def _harden(self, claim: str, evidence: str, nli: NLIResult) -> NLIResult:
        """Fuse targeted lexical conflict detectors into a neural NLI result."""
        h = analyze(claim)
        window, _ = best_window(h, evidence)
        conflicts = find_conflicts(h, window, analyze(evidence))
        boost = 0.0
        reasons = list(nli.reasons)
        for c in conflicts:
            if c.kind not in ("number", "entity"):
                continue
            rest, _ = coverage(h, window.stems, exclude=c.tokens)
            q = max(0.0, min(1.0, (rest - 0.25) / 0.45))
            if c.strength * q > boost:
                boost = c.strength * q
            if c.strength * q >= 0.3 and c.reason not in reasons:
                reasons.append(c.reason)
        if boost <= nli.contradiction:
            return NLIResult(nli.entailment, nli.neutral, nli.contradiction, reasons)
        scale = (1 - boost) / max(1e-9, nli.entailment + nli.neutral)
        return NLIResult(nli.entailment * scale, nli.neutral * scale, boost, reasons)

    def _ground(
        self, claims: list[Claim], retriever: HybridRetriever, sources: Sequence[int] | None = None
    ) -> list[ClaimResult]:
        cfg = self.config
        evidences = [retriever.search(c.text, k=cfg.top_k, sources=sources) for c in claims]
        pairs = [(e.text, c.text) for c, evs in zip(claims, evidences) for e in evs]
        preds = self.backend.predict(pairs) if pairs else []
        harden = cfg.fact_checks and not self.backend.name.startswith("lexical")
        out: list[ClaimResult] = []
        k = 0
        for c, evs in zip(claims, evidences):
            chunk = preds[k : k + len(evs)]
            k += len(evs)
            if harden:
                chunk = [self._harden(c.text, e.text, p) for e, p in zip(evs, chunk)]
            if not chunk:
                nli = NLIResult(0.0, 1.0, 0.0, ["no evidence retrieved"])
                out.append(ClaimResult(c, Label.UNVERIFIABLE, self._score(nli), [], nli, {}, list(nli.reasons)))
                continue
            best_i = max(
                range(len(chunk)),
                key=lambda i: (max(chunk[i].entailment, chunk[i].contradiction), chunk[i].entailment),
            )
            nli = chunk[best_i]
            ordered: list[Evidence] = [evs[best_i]] + [e for i, e in enumerate(evs) if i != best_i]
            signals = {
                "entailment": nli.entailment,
                "neutral": nli.neutral,
                "contradiction": nli.contradiction,
                "retrieval": evs[best_i].score,
            }
            score = self._score(nli)
            signals["grounded"] = score
            out.append(ClaimResult(c, nli.label, score, ordered, nli, signals, list(nli.reasons)))
        return out

    def _check_citations(
        self, results: list[ClaimResult], sources: list[str], retriever: HybridRetriever
    ) -> CitationSummary:
        n_src = len(sources)
        supported_claims = 0
        total_cites = 0
        good_cites = 0
        cited_claims = 0
        issues: list[str] = []
        for r in results:
            cites = list(r.claim.citations)
            if not cites:
                r.citation_status = "uncited"
                continue
            cited_claims += 1
            valid = [i for i in cites if 1 <= i <= n_src]
            invalid = [i for i in cites if i not in valid]
            if invalid:
                issues.append(f"claim {r.claim.index}: cites non-existent source(s) {invalid}")
            total_cites += len(cites)
            per_cite_ok = []
            for i in valid:
                res = self._ground([r.claim], retriever, sources=[i - 1])[0]
                ok = res.label == Label.SUPPORTED
                per_cite_ok.append(ok)
                good_cites += int(ok)
            if any(per_cite_ok):
                r.citation_status = "supported"
                supported_claims += 1
            elif invalid and not valid:
                r.citation_status = "invalid_citation"
            elif r.label == Label.SUPPORTED:
                r.citation_status = "misattributed"
                issues.append(f"claim {r.claim.index}: supported by the sources but not by the cited {valid}")
            else:
                r.citation_status = "unsupported"
                issues.append(f"claim {r.claim.index}: cited source(s) {valid} do not support the claim")
            if r.citation_status != "supported":
                r.reasons.append(f"citation {r.citation_status}")
        total = len(results)
        return CitationSummary(
            citation_recall=supported_claims / total if total else 0.0,
            citation_precision=good_cites / total_cites if total_cites else 0.0,
            cited_claims=cited_claims,
            total_claims=total,
            issues=issues,
        )


_DEFAULT: Detector | None = None


def detect(
    text: str,
    context: str | Sequence[str] | None = None,
    samples: Sequence[str] | None = None,
    sources: Sequence[str] | None = None,
    evidence: str | Sequence[str] | None = None,
    **config: Any,
) -> DetectionReport:
    """One-call API. Extra keyword arguments are :class:`DetectorConfig` fields."""
    global _DEFAULT
    if config:
        return Detector(**config).detect(text, context, samples, sources, evidence)
    if _DEFAULT is None:
        _DEFAULT = Detector()
    return _DEFAULT.detect(text, context, samples, sources, evidence)


def verify(claim: str, context: str | Sequence[str], **config: Any) -> ClaimResult:
    """Verify a single claim against reference context."""
    return Detector(**config).verify(claim, context)

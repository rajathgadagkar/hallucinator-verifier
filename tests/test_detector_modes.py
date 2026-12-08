"""Tests for all Detector modes, NLI backends, citations, selfcheck, coverage and hardening."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from hallucination_verifier import Detector, DetectorConfig, coverage_score, detect, omission_risk, verify
from hallucination_verifier.detector import aggregate
from hallucination_verifier.llm import ChatClient
from hallucination_verifier.nli import EnsembleNLI, LexicalNLI, available_backends, get_backend
from hallucination_verifier.nli.judge import LLMJudgeNLI
from hallucination_verifier.types import Label, NLIResult


class _StubBackend:
    """Mock neural backend that always returns high entailment (simulating a missed numeric error)."""

    name = "stub-neural"

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        return [NLIResult(0.95, 0.03, 0.02) for _ in pairs]


def test_grounded_detection_and_single_claim_verify() -> None:
    ctx = "The Eiffel Tower is in Paris. It was completed in 1889 and stands 330 metres tall."
    report = detect("The Eiffel Tower is in Paris. It was completed in 1887.", context=ctx)
    assert report.is_hallucinated
    assert report.counts["supported"] == 1
    assert report.counts["contradicted"] == 1
    assert "grounded" in report.modes

    single = verify("The Eiffel Tower is 330 metres tall.", ctx)
    assert single.label == Label.SUPPORTED


def test_fact_check_hardening_catches_missed_numeric_contradiction() -> None:
    ctx = "Apollo 11 landed on the Moon in 1969."
    claim = "Apollo 11 landed on the Moon in 1972."
    det_plain = Detector(DetectorConfig(fact_checks=False), backend=_StubBackend())
    det_hard = Detector(DetectorConfig(fact_checks=True), backend=_StubBackend())
    assert det_plain.verify(claim, ctx).label == Label.SUPPORTED
    hard_res = det_hard.verify(claim, ctx)
    assert hard_res.label == Label.CONTRADICTED
    assert any("number mismatch" in r for r in hard_res.reasons)


def test_selfcheck_modes() -> None:
    primary = "Marie Curie was born in Warsaw in 1867. She won the Nobel Prize in Literature in 1911."
    samples = [
        "Marie Curie was born in Warsaw in 1867. She won the Nobel Prize in Chemistry in 1911.",
        "Born in Warsaw in 1867, Marie Curie received the 1911 Nobel Prize in Chemistry.",
        "Marie Curie was born in Warsaw in 1867 and won the 1911 Nobel Prize in Chemistry.",
    ]
    for method in ("nli", "ngram", "hybrid"):
        report = detect(primary, samples=samples, selfcheck_method=method)
        assert "selfcheck" in report.modes
        assert len(report.claims) == 2
        assert report.claims[1].score > report.claims[0].score


def test_combined_grounded_and_selfcheck() -> None:
    ctx = "Python was released in 1991."
    samples = ["Python was released in 1991.", "Guido van Rossum released Python in 1991."]
    report = detect("Python was released in 1991.", context=ctx, samples=samples)
    assert "grounded" in report.modes and "selfcheck" in report.modes
    assert "selfcheck" in report.claims[0].signals
    assert not report.is_hallucinated


def test_citation_verification() -> None:
    sources = [
        "Python was created by Guido van Rossum and released in 1991.",
        "Rust was designed by Graydon Hoare and reached 1.0 in 2015.",
    ]
    text = (
        "Python was released in 1991 [1]. "
        "Rust reached 1.0 in 2015 [1]. "
        "Python was created by Graydon Hoare [2]. "
        "Go was released in 2009 [9]. "
        "Rust was designed by Graydon Hoare."
    )
    report = detect(text, sources=sources)
    assert report.citations is not None
    statuses = [c.citation_status for c in report.claims]
    assert statuses == ["supported", "misattributed", "unsupported", "invalid_citation", "uncited"]
    assert 0.0 < report.citations.citation_recall < 1.0
    assert 0.0 < report.citations.citation_precision < 1.0
    assert len(report.citations.issues) >= 3


def test_coverage_and_omission_risk() -> None:
    evidence = [
        "The drug reduced symptoms by 40% in the trial.",
        "Side effects included nausea in 12% of patients.",
        "The trial lasted 6 months with 500 participants.",
    ]
    partial = coverage_score("The drug reduced symptoms by 40% in the trial.", evidence)
    assert 0.1 < partial.coverage < 0.7
    assert partial.omission_risk == pytest.approx(1.0 - partial.coverage)
    assert len(partial.missing) == 2
    assert omission_risk("The drug reduced symptoms by 40% in the trial.", evidence) == pytest.approx(
        partial.omission_risk
    )

    report = detect("The drug reduced symptoms by 40% in the trial.", context=evidence, compute_coverage=True)
    assert report.coverage is not None
    assert "coverage" in report.modes


def test_hedging_detection() -> None:
    ctx = "The Eiffel Tower was completed in 1889."
    report = detect("I think the Eiffel Tower was completed in 1889. It is possibly in Paris.", context=ctx)
    assert report.hedge_ratio == 1.0
    assert all(c.hedged for c in report.claims)


def test_aggregations_and_config_loading(tmp_path: Path) -> None:
    scores = [0.1, 0.9]
    assert aggregate(scores, "mean") == pytest.approx(0.5)
    assert aggregate(scores, "max") == pytest.approx(0.9)
    assert aggregate(scores, "mean_max") == pytest.approx(0.7)
    assert aggregate(scores, "noisy_or") == pytest.approx(1 - 0.9 * 0.1)
    assert aggregate(scores, "fraction", threshold=0.5) == pytest.approx(0.5)
    assert aggregate([], "mean") == 0.0
    with pytest.raises(ValueError):
        aggregate(scores, "unknown")

    cfg_json = tmp_path / "cfg.json"
    cfg_json.write_text(json.dumps({"threshold": 0.65, "aggregation": "max"}))
    cfg = DetectorConfig.from_file(cfg_json)
    assert cfg.threshold == 0.65 and cfg.aggregation == "max"

    cfg_toml = tmp_path / "pyproject.toml"
    cfg_toml.write_text("[tool.hallucination_verifier]\nthreshold = 0.7\ntop_k = 5\n")
    cfg2 = DetectorConfig.from_file(cfg_toml)
    assert cfg2.threshold == 0.7 and cfg2.top_k == 5

    with pytest.raises(ValueError):
        DetectorConfig.from_dict({"not_a_real_key": 1})


def test_ensemble_and_llm_judge_backends() -> None:
    assert "lexical" in available_backends()
    assert isinstance(get_backend("lexical"), LexicalNLI)
    with pytest.raises(ValueError):
        get_backend("nonexistent")

    def judge_transport(_u: str, _h: dict[str, str], payload: dict[str, Any], _t: float) -> dict[str, Any]:
        user_msg = payload["messages"][1]["content"]
        if "1887" in user_msg:
            reply = {"label": "contradicted", "confidence": 0.95, "rationale": "Wrong year"}
        else:
            reply = {"label": "supported", "confidence": 0.9, "rationale": "Matches evidence"}
        return {"choices": [{"message": {"content": f"```json\n{json.dumps(reply)}\n```"}}]}

    judge = LLMJudgeNLI(client=ChatClient(model="mock", transport=judge_transport), max_workers=2)
    ens = EnsembleNLI([LexicalNLI(), judge], weights=[0.4, 0.6])
    preds = ens.predict(
        [
            ("Completed in 1889.", "Completed in 1889."),
            ("Completed in 1889.", "Completed in 1887."),
        ]
    )
    assert preds[0].label == Label.SUPPORTED
    assert preds[1].label == Label.CONTRADICTED
    assert any("llm: Wrong year" in r for r in preds[1].reasons)

    # Error tolerance when transport fails
    def fail_transport(_u: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
        raise TimeoutError("boom")

    broken = LLMJudgeNLI(client=ChatClient(model="mock", transport=fail_transport), max_workers=1)
    res = broken.predict([("A", "B")])[0]
    assert res.label == Label.UNVERIFIABLE
    assert any("llm judge error" in r for r in res.reasons)


def test_detect_batch() -> None:
    det = Detector()
    reports = det.detect_batch(
        [
            {"text": "Water boils at 100 C.", "context": "Water boils at 100 C."},
            {"text": "Water boils at 50 C.", "context": "Water boils at 100 C."},
        ]
    )
    assert not reports[0].is_hallucinated
    assert reports[1].is_hallucinated

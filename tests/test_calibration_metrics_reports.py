"""Tests for calibration, metrics, and report renderers."""

from __future__ import annotations

from pathlib import Path

import pytest

from hallucination_verifier import Calibrator, Detector, DetectorConfig, detect, fit_calibrator
from hallucination_verifier.metrics import (
    auroc,
    average_precision,
    best_threshold,
    brier,
    classification_report,
    expected_calibration_error,
    precision_recall_f1,
)


def test_metrics_values_and_edge_cases() -> None:
    y = [0, 0, 1, 1]
    s = [0.1, 0.3, 0.7, 0.9]
    p, r, f = precision_recall_f1(y, [0, 0, 1, 1])
    assert (p, r, f) == (1.0, 1.0, 1.0)
    assert auroc(y, s) == pytest.approx(1.0)
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert average_precision(y, s) == pytest.approx(1.0)
    assert 0.0 <= expected_calibration_error(y, s) <= 0.3
    assert 0.0 <= brier(y, s) <= 0.1
    t, bf = best_threshold(y, s)
    assert bf == pytest.approx(1.0) and 0.3 < t <= 0.7
    rep = classification_report(y, s, threshold=0.5)
    assert rep["accuracy"] == 1.0 and rep["n"] == 4


def test_calibrators_roundtrip_and_detector_integration(tmp_path: Path) -> None:
    scores = [0.05, 0.1, 0.15, 0.2, 0.75, 0.85, 0.9, 0.95]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    for method in ("platt", "isotonic"):
        cal = fit_calibrator(scores, labels, method=method)
        assert cal(0.05) < cal(0.95)
        path = tmp_path / f"{method}.json"
        cal.save(path)
        loaded = Calibrator.load(path)
        assert loaded(0.1) == pytest.approx(cal(0.1))
        assert loaded(0.9) == pytest.approx(cal(0.9))

        det = Detector(DetectorConfig(calibration=str(path)))
        rep = det.detect("Mars has two moons.", context="Mars has two moons.")
        assert "raw_score" in rep.claims[0].signals

    with pytest.raises(ValueError):
        fit_calibrator(scores, labels, method="unknown")


def test_report_renderers() -> None:
    sources = ["The Eiffel Tower is in Paris and was completed in 1889."]
    rep = detect(
        "The Eiffel Tower is in Paris [1]. It was completed in 1887 [1].",
        sources=sources,
        compute_coverage=True,
    )
    txt = rep.to_text()
    assert "HALLUCINATION RISK" in txt and "citation_recall" in txt and "coverage=" in txt
    md = rep.to_markdown()
    assert "## hallucination-verifier report" in md and "| # | Verdict |" in md
    html_doc = rep.to_html()
    assert "<!doctype html>" in html_doc and "<mark " in html_doc
    as_json = rep.to_json()
    assert '"is_hallucinated": true' in as_json

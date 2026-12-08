"""hallucination_verifier - claim-level hallucination detection for LLM outputs."""

from __future__ import annotations

from hallucination_verifier.calibration import Calibrator, IsotonicCalibrator, PlattCalibrator, fit_calibrator
from hallucination_verifier.claims import LLMExtractor, RuleBasedExtractor, extract_claims
from hallucination_verifier.coverage import coverage_score, omission_risk
from hallucination_verifier.detector import Detector, DetectorConfig, aggregate, detect, verify
from hallucination_verifier.nli import get_backend
from hallucination_verifier.retrieval import HybridRetriever
from hallucination_verifier.types import (
    CitationSummary,
    Claim,
    ClaimResult,
    CoverageResult,
    DetectionReport,
    Evidence,
    Label,
    NLIResult,
)

__version__ = "0.1.0"

__all__ = [
    "Calibrator",
    "CitationSummary",
    "Claim",
    "ClaimResult",
    "CoverageResult",
    "DetectionReport",
    "Detector",
    "DetectorConfig",
    "Evidence",
    "HybridRetriever",
    "IsotonicCalibrator",
    "LLMExtractor",
    "Label",
    "NLIResult",
    "PlattCalibrator",
    "RuleBasedExtractor",
    "__version__",
    "aggregate",
    "coverage_score",
    "detect",
    "extract_claims",
    "fit_calibrator",
    "get_backend",
    "omission_risk",
    "verify",
]

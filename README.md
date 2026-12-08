# hallucination-verifier

[![CI](https://github.com/rajathgadagkar/hallucinator-verifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rajathgadagkar/hallucinator-verifier/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Claim-level hallucination detection for LLM outputs.**

`hallucination-verifier` decomposes LLM responses into atomic, independently verifiable claims and evaluates them across five complementary signals — with **zero required runtime dependencies** out of the box, and pluggable **Transformer NLI**, **LLM-as-a-judge**, and **Ensemble** backends when you want neural accuracy.

## Why hallucination-verifier?

| Capability | What it catches |
|---|---|
| **Hybrid Retrieval + NLI Grounding** | Fabricated or contradicted claims against caller-supplied context using BM25 + character n-gram TF-IDF (RRF) + optional dense embeddings |
| **Targeted Fact-Check Hardening** | Numeric mismatches (dates, quantities, percentages, ordinals), entity swaps, antonym flips, and negation inversions — even when neural NLI models miss subtle number edits |
| **ALCE-Style Citation Verification** | Misattributed, unsupported, invalid (`[9]`), and missing inline citations with citation recall & precision |
| **Reference-Free Self-Consistency** | Hallucinations without ground truth by scoring agreement across multiple sampled responses (NLI, n-gram surprise, or hybrid) |
| **Coverage & Omission Risk** | Selective truth / sycophantic omission — measures the importance-weighted fraction of reference facts actually conveyed |
| **Score Calibration & Reporting** | Platt scaling & isotonic regression calibrators (JSON-serialisable), hedging detection, and Text / JSON / Markdown / self-contained HTML reports |

## Architecture

```text
LLM response
  ├─► Claim Extractor (rule-based compound splitting + pronoun resolution, or LLM)
  │     ├─► Grounded mode:   Hybrid Retriever (BM25 + char n-gram + optional dense, RRF)
  │     │                      └─► NLI Backend (lexical | transformer | llm | ensemble)
  │     │                            └─► Fact-Check Hardening (numbers, entities, antonyms, negation)
  │     ├─► Citation mode:   Inline [1], [2-3] verification against numbered sources
  │     ├─► SelfCheck mode:  Cross-sample consistency (NLI + unigram surprise)
  │     └─► Coverage mode:   Importance-weighted reference fact coverage / omission risk
  ├─► Optional Calibration (Platt / Isotonic) + Hedging Analysis
  └─► DetectionReport (per-claim verdicts, spans, reasons, score → Text / JSON / MD / HTML)
```

## Installation

Core library (zero dependencies, works offline):

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[transformers]"   # Hugging Face DeBERTa / RoBERTa NLI + dense retrieval
pip install -e ".[server]"         # FastAPI REST API + interactive HTML playground
pip install -e ".[all]"            # Everything
```

## Quickstart

### 1. Grounded Verification (RAG + NLI + Fact Checks)

```python
from hallucination_verifier import detect

context = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was completed in 1889 and stands 330 metres tall."
)
response = "The Eiffel Tower is in Paris. It was completed in 1887 and stands 330 metres tall."

report = detect(response, context=context)
print(report.score, report.is_hallucinated)
for claim in report.flagged:
    print(claim.label, claim.score, claim.claim.text, claim.reasons)
```

### 2. Citation Verification

```python
from hallucination_verifier import detect

sources = [
    "Python was created by Guido van Rossum and first released in 1991.",
    "Rust was designed by Graydon Hoare and reached version 1.0 in 2015.",
]
report = detect("Python was released in 1991 [1]. Rust was created by Guido van Rossum [2].", sources=sources)
print(report.citations)  # citation_recall, citation_precision, issues
```

### 3. Reference-Free Self-Consistency (SelfCheck)

```python
from hallucination_verifier import detect

primary = "Marie Curie was born in Warsaw in 1867. She won the Nobel Prize in Literature in 1911."
samples = [
    "Marie Curie was born in Warsaw in 1867. She won the Nobel Prize in Chemistry in 1911.",
    "Born in Warsaw in 1867, Marie Curie received the 1911 Nobel Prize in Chemistry.",
]
report = detect(primary, samples=samples)  # supports selfcheck_method="nli" | "ngram" | "hybrid"
```

### 4. Coverage & Omission Risk

```python
from hallucination_verifier import coverage_score

evidence = [
    "The drug reduced symptoms by 40% in the trial.",
    "Side effects included nausea in 12% of patients.",
    "The trial lasted 6 months with 500 participants.",
]
cov = coverage_score("The drug reduced symptoms by 40% in the trial.", evidence)
print(f"coverage={cov.coverage:.0%}, omission_risk={cov.omission_risk:.0%}")
```

### 5. Pluggable Backends & Calibration

```python
from hallucination_verifier import Detector, DetectorConfig, fit_calibrator

# Transformer NLI (with automatic lexical fact-check hardening)
det = Detector(DetectorConfig(backend="transformer"))

# Any OpenAI-compatible LLM-as-a-judge (OpenAI, Ollama, vLLM, Groq, OpenRouter)
det_llm = Detector(DetectorConfig(
    backend="llm",
    backend_options={"model": "gpt-4o-mini", "base_url": "https://api.openai.com/v1"},
))

# Weighted ensemble
det_ens = Detector(DetectorConfig(backend="ensemble", backend_options={"members": ["lexical", "transformer"]}))

# Fit and save a domain calibrator
cal = fit_calibrator(scores=[0.1, 0.2, 0.8, 0.9], labels=[0, 0, 1, 1], method="platt")
cal.save("calibrator.json")
det_cal = Detector(DetectorConfig(calibration="calibrator.json"))
```

## CLI

```bash
# Check a single response (supports literal text, @file, or - for stdin)
hallucination-verifier check "The Eiffel Tower was completed in 1887." \
  -c "The Eiffel Tower was completed in 1889 in Paris." \
  --format html -o report.html --fail-on-hallucination

# Batch-score a JSONL file
hallucination-verifier batch responses.jsonl -o scored.jsonl

# Evaluate on a labelled benchmark
hallucination-verifier eval benchmarks/dataset.jsonl

# Fit a score calibrator
hallucination-verifier calibrate benchmarks/dataset.jsonl -o calibrator.json --method platt

# Launch the FastAPI server + interactive playground
hallucination-verifier serve --host 0.0.0.0 --port 8000
```

## REST API & Web Playground

Start the server with `hallucination-verifier serve` and visit `http://localhost:8000/` for an interactive claim-highlighting playground, or call the API directly:

- `GET /health` — service status and active backend
- `POST /v1/extract` — decompose text into atomic claims
- `POST /v1/detect` — full JSON detection report
- `POST /v1/detect/html` — self-contained highlighted HTML report
- `POST /v1/batch` — verify up to 100 items in one request

## Benchmark

Evaluated on the included 60-example multi-category benchmark ([`benchmarks/dataset.jsonl`](benchmarks/dataset.jsonl)) covering exact support, paraphrases, numeric errors, entity swaps, negation/antonym flips, fabrications, and mixed multi-claim responses using the zero-dependency `lexical` backend:

| Metric | Value |
|---|---|
| Accuracy | 98.3% |
| Precision | 100.0% |
| Recall | 97.5% |
| F1 | 98.7% |
| AUROC | 0.986 |
| Latency | ~1.0 ms / example |

Reproduce:

```bash
python benchmarks/evaluate.py
```

## Development

```bash
pip install -e ".[dev]"
ruff check src/ tests/ benchmarks/ examples/
ruff format --check src/ tests/ benchmarks/ examples/
mypy src/
pytest --cov=hallucination_verifier
```

## License

MIT License — see [LICENSE](LICENSE).

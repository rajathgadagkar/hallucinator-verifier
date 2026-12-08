"""Reference-free detection via sampling consistency (SelfCheckGPT-style).

If a model actually *knows* a fact it tends to restate it consistently across
stochastic samples; hallucinated details vary from sample to sample. Each claim
of the primary response is checked against N alternative samples.

Methods
-------
``nli``     P(not entailed) of the claim given each sample (contradiction weighted higher)
``ngram``   unigram surprise of the claim under a model fitted on the samples
``hybrid``  weighted mix of both (default)
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from hallucination_verifier.lexicon import STOPWORDS
from hallucination_verifier.nli.base import NLIBackend
from hallucination_verifier.text import stem, tokenize
from hallucination_verifier.types import Claim


def nli_consistency(claims: Sequence[Claim], samples: Sequence[str], backend: NLIBackend) -> list[float]:
    """Inconsistency score in [0, 1] per claim (higher = more likely hallucinated)."""
    if not samples or not claims:
        return [0.5] * len(claims)
    pairs = [(s, c.text) for c in claims for s in samples]
    results = backend.predict(pairs)
    out: list[float] = []
    n = len(samples)
    for i in range(len(claims)):
        chunk = results[i * n : (i + 1) * n]
        vals = [r.contradiction + 0.6 * r.neutral for r in chunk]
        out.append(min(1.0, sum(vals) / n))
    return out


def ngram_consistency(claims: Sequence[Claim], samples: Sequence[str]) -> list[float]:
    """Normalised average unigram surprise of claim content words under the samples."""
    if not samples or not claims:
        return [0.5] * len(claims)
    counts: Counter[str] = Counter()
    for s in samples:
        counts.update(stem(t) for t in tokenize(s) if t not in STOPWORDS)
    vocab = len(counts) + 1
    total = sum(counts.values())
    max_surprise = math.log(total + vocab)
    out: list[float] = []
    for c in claims:
        terms = [stem(t) for t in tokenize(c.text) if t not in STOPWORDS]
        if not terms:
            out.append(0.5)
            continue
        surprises = [-math.log((counts.get(t, 0) + 1) / (total + vocab)) for t in terms]
        # average of mean and max surprise (SelfCheck-Ngram "avg" and "max" variants)
        score = 0.5 * (sum(surprises) / len(surprises)) + 0.5 * max(surprises)
        out.append(max(0.0, min(1.0, score / max_surprise)))
    return out


def selfcheck(
    claims: Sequence[Claim],
    samples: Sequence[str],
    backend: NLIBackend,
    method: str = "hybrid",
    ngram_weight: float = 0.3,
) -> list[float]:
    """Score claims by consistency with ``samples`` using the chosen ``method``."""
    method = method.lower()
    if method == "nli":
        return nli_consistency(claims, samples, backend)
    if method == "ngram":
        return ngram_consistency(claims, samples)
    if method == "hybrid":
        a = nli_consistency(claims, samples, backend)
        b = ngram_consistency(claims, samples)
        return [(1 - ngram_weight) * x + ngram_weight * y for x, y in zip(a, b)]
    raise ValueError(f"Unknown selfcheck method {method!r}; use 'nli', 'ngram' or 'hybrid'")

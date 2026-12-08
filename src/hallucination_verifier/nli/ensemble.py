"""Weighted ensemble of NLI backends."""

from __future__ import annotations

from collections.abc import Sequence

from hallucination_verifier.nli.base import NLIBackend
from hallucination_verifier.types import NLIResult


class EnsembleNLI:
    """Average the probability vectors of several backends.

    Contradiction evidence is combined with a soft-max rule: if any member is
    highly confident about a contradiction the ensemble keeps most of that
    confidence, because targeted conflict detectors (numbers, entities) are
    precise but have low recall.
    """

    name = "ensemble"

    def __init__(self, backends: Sequence[NLIBackend], weights: Sequence[float] | None = None) -> None:
        if not backends:
            raise ValueError("EnsembleNLI needs at least one backend")
        self.backends = list(backends)
        w = list(weights) if weights else [1.0] * len(self.backends)
        if len(w) != len(self.backends):
            raise ValueError("weights must match the number of backends")
        total = sum(w)
        self.weights = [x / total for x in w]
        self.name = "ensemble(" + ",".join(b.name for b in self.backends) + ")"

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        outputs = [b.predict(pairs) for b in self.backends]
        results: list[NLIResult] = []
        for i in range(len(pairs)):
            e = sum(w * out[i].entailment for w, out in zip(self.weights, outputs))
            n = sum(w * out[i].neutral for w, out in zip(self.weights, outputs))
            c = sum(w * out[i].contradiction for w, out in zip(self.weights, outputs))
            c_max = max(out[i].contradiction for out in outputs)
            c = max(c, 0.8 * c_max)
            reasons: list[str] = []
            for out in outputs:
                for r in out[i].reasons:
                    if r not in reasons:
                        reasons.append(r)
            results.append(NLIResult(e, n, c, reasons).normalized())
        return results

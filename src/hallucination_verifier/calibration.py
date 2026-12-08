"""Score calibration (Platt scaling and isotonic regression).

Raw detector scores are not guaranteed to be probabilities. Fit a calibrator
on a small labelled set from *your* domain, save it as JSON and pass it to the
detector (``DetectorConfig(calibration="calib.json")``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class Calibrator:
    """Base class with JSON persistence."""

    method = "identity"

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> Calibrator:
        return self

    def transform(self, score: float) -> float:
        return score

    def __call__(self, score: float) -> float:
        return self.transform(score)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @staticmethod
    def load(path: str | Path) -> Calibrator:
        return Calibrator.from_dict(json.loads(Path(path).read_text()))

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Calibrator:
        method = data.get("method", "identity")
        if method == "platt":
            return PlattCalibrator(float(data["a"]), float(data["b"]))
        if method == "isotonic":
            return IsotonicCalibrator([float(x) for x in data["x"]], [float(y) for y in data["y"]])
        return Calibrator()


class PlattCalibrator(Calibrator):
    """Logistic regression on the logit of the raw score."""

    method = "platt"

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a, self.b = a, b

    def fit(
        self, scores: Sequence[float], labels: Sequence[int], epochs: int = 2000, lr: float = 0.1
    ) -> Calibrator:
        xs = [_logit(s) for s in scores]
        # Platt's target smoothing to avoid overconfidence
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        t_pos = (n_pos + 1) / (n_pos + 2)
        t_neg = 1 / (n_neg + 2)
        ys = [t_pos if y else t_neg for y in labels]
        a, b = 1.0, 0.0
        n = len(xs) or 1
        for _ in range(epochs):
            ga = gb = 0.0
            for x, y in zip(xs, ys):
                p = 1 / (1 + math.exp(-(a * x + b)))
                ga += (p - y) * x
                gb += p - y
            a -= lr * ga / n
            b -= lr * gb / n
        self.a, self.b = a, b
        return self

    def transform(self, score: float) -> float:
        z = self.a * _logit(score) + self.b
        return 1 / (1 + math.exp(-max(-60.0, min(60.0, z))))

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "a": self.a, "b": self.b}


class IsotonicCalibrator(Calibrator):
    """Monotone step function fitted with pool-adjacent-violators."""

    method = "isotonic"

    def __init__(self, x: list[float] | None = None, y: list[float] | None = None) -> None:
        self.x = x or [0.0, 1.0]
        self.y = y or [0.0, 1.0]

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> Calibrator:
        pairs = sorted(zip(scores, labels))
        blocks: list[list[float]] = []  # [sum_y, count, x_min, x_max]
        for s, label in pairs:
            blocks.append([float(label), 1.0, s, s])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                y2, c2, _, hi2 = blocks.pop()
                blocks[-1][0] += y2
                blocks[-1][1] += c2
                blocks[-1][3] = hi2
        self.x, self.y = [], []
        for sy, c, lo, hi in blocks:
            self.x.append((lo + hi) / 2)
            self.y.append(sy / c)
        if len(self.x) == 1:
            self.x.append(self.x[0] + 1e-6)
            self.y.append(self.y[0])
        return self

    def transform(self, score: float) -> float:
        if score <= self.x[0]:
            return self.y[0]
        if score >= self.x[-1]:
            return self.y[-1]
        for i in range(1, len(self.x)):
            if score <= self.x[i]:
                x0, x1, y0, y1 = self.x[i - 1], self.x[i], self.y[i - 1], self.y[i]
                return y0 + (y1 - y0) * (score - x0) / ((x1 - x0) or 1e-12)
        return self.y[-1]  # pragma: no cover

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "x": self.x, "y": self.y}


def fit_calibrator(scores: Sequence[float], labels: Sequence[int], method: str = "platt") -> Calibrator:
    if method == "platt":
        return PlattCalibrator().fit(scores, labels)
    if method == "isotonic":
        return IsotonicCalibrator().fit(scores, labels)
    raise ValueError(f"Unknown calibration method {method!r}")

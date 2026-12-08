"""Evaluation metrics implemented without third-party dependencies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision_recall_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[float, float, float]:
    c = confusion(y_true, y_pred)
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties averaged)."""
    pairs = sorted(zip(scores, y_true))
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(y_true: Sequence[int], scores: Sequence[float]) -> float:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    hits = 0
    total = 0.0
    for rank, idx in enumerate(order, start=1):
        if y_true[idx] == 1:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def expected_calibration_error(y_true: Sequence[int], probs: Sequence[float], bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    err = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(y_true[i] for i in idx) / len(idx)
        err += len(idx) / n * abs(conf - acc)
    return err


def brier(y_true: Sequence[int], probs: Sequence[float]) -> float:
    return sum((p - t) ** 2 for t, p in zip(y_true, probs)) / len(probs) if probs else 0.0


def best_threshold(y_true: Sequence[int], scores: Sequence[float]) -> tuple[float, float]:
    """Threshold maximising F1. Returns ``(threshold, f1)``."""
    best_t, best_f = 0.5, -1.0
    for t in sorted(set(scores)):
        _, _, f = precision_recall_f1(y_true, [int(s >= t) for s in scores])
        if f > best_f:
            best_t, best_f = t, f
    return best_t, best_f


def classification_report(
    y_true: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> dict[str, Any]:
    y_pred = [int(s >= threshold) for s in scores]
    p, r, f = precision_recall_f1(y_true, y_pred)
    acc = sum(1 for t, q in zip(y_true, y_pred) if t == q) / len(y_true) if y_true else 0.0
    return {
        "n": len(y_true),
        "threshold": threshold,
        "accuracy": acc,
        "precision": p,
        "recall": r,
        "f1": f,
        "auroc": auroc(y_true, scores),
        "average_precision": average_precision(y_true, scores),
        "ece": expected_calibration_error(y_true, scores),
        "brier": brier(y_true, scores),
        "confusion": confusion(y_true, y_pred),
    }

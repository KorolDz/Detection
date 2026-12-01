"""Чистые метрики качества детекции — используются для отчёта и оценки ансамбля.

Метрики считаются относительно класса «fake» (положительный класс — фальшивка).
Реализация не тянет sklearn, чтобы модуль работал в любом окружении и был
тривиально тестируемым.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Metrics:
    n: int
    accuracy: float
    roc_auc: float
    eer: float
    threshold: float

    def as_dict(self) -> dict[str, float]:
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 4),
            "roc_auc": round(self.roc_auc, 4),
            "eer": round(self.eer, 4),
            "threshold": round(self.threshold, 4),
        }


def accuracy(labels: list[int], scores: list[float], threshold: float = 0.5) -> float:
    if not labels:
        return 0.0
    correct = sum((1 if s >= threshold else 0) == int(y) for y, s in zip(labels, scores))
    return correct / len(labels)


def roc_auc(labels: list[int], scores: list[float]) -> float:
    """ROC-AUC по рангам (эквивалент sklearn.metrics.roc_auc_score)."""
    positives = [s for y, s in zip(labels, scores) if int(y) == 1]
    negatives = [s for y, s in zip(labels, scores) if int(y) == 0]
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def eer(labels: list[int], scores: list[float]) -> tuple[float, float]:
    """Equal Error Rate и порог, при котором FPR ≈ FNR."""
    if not labels:
        return float("nan"), 0.5
    positives = sum(1 for y in labels if int(y) == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan"), 0.5

    best_gap = None
    best_eer, best_thr = 1.0, 0.5
    for thr in sorted(set(scores)):
        fnr = sum(1 for y, s in zip(labels, scores) if int(y) == 1 and s < thr) / positives
        fpr = sum(1 for y, s in zip(labels, scores) if int(y) == 0 and s >= thr) / negatives
        gap = abs(fnr - fpr)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_eer = (fnr + fpr) / 2.0
            best_thr = thr
    return float(best_eer), float(best_thr)


def evaluate(labels: list[int], scores: list[float], threshold: float | None = None) -> Metrics:
    """Считает набор метрик. Если threshold не задан — берётся порог EER."""
    e, thr = eer(labels, scores)
    chosen = thr if threshold is None else threshold
    return Metrics(
        n=len(labels),
        accuracy=accuracy(labels, scores, chosen),
        roc_auc=roc_auc(labels, scores),
        eer=e,
        threshold=chosen,
    )

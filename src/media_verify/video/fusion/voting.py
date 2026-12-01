"""Объединение результатов детекторов (голосование ансамбля).

Поддерживаются три стратегии:
  * soft_voting  — взвешенное среднее вероятностей (устойчиво, по умолчанию);
  * stacking     — мета-классификатор поверх вероятностей всех моделей (точнее,
                   если есть откалиброванные веса и обучающая выборка);
  * hard_voting  — большинство голосов (наглядно, но теряет уверенность).
"""
from __future__ import annotations

from typing import Any

from ..core.schemas import DetectorScore, FusionResult, Verdict


def _available(scores: list[DetectorScore]) -> list[DetectorScore]:
    return [s for s in scores if s.available and s.prob_fake is not None]


def weighted_soft_vote(scores: list[DetectorScore], weights: dict[str, float] | None = None) -> float:
    weights = weights or {}
    total = 0.0
    accumulated = 0.0
    for score in _available(scores):
        weight = float(weights.get(score.detector_id, 1.0))
        accumulated += weight * float(score.prob_fake)
        total += weight
    if total <= 0:
        return 0.5
    return accumulated / total


def hard_vote(scores: list[DetectorScore], threshold: float = 0.5) -> float:
    available = _available(scores)
    if not available:
        return 0.5
    votes = sum(1 for score in available if float(score.prob_fake) >= threshold)
    return votes / len(available)


def stacking_vote(scores: list[DetectorScore], meta: dict[str, Any]) -> float:
    """meta = {"model": sklearn-классификатор, "feature_ids": [id, ...]}."""
    import numpy as np

    feature_ids = meta["feature_ids"]
    by_id = {score.detector_id: score for score in _available(scores)}
    missing = [fid for fid in feature_ids if fid not in by_id]
    if missing:
        raise KeyError(f"Для stacking недоступны признаки: {missing}")

    features = np.array([[float(by_id[fid].prob_fake) for fid in feature_ids]], dtype="float32")
    proba = meta["model"].predict_proba(features)[0]
    return float(proba[1]) if len(proba) > 1 else float(proba[0])


def fuse(
    scores: list[DetectorScore],
    method: str = "soft_voting",
    threshold: float = 0.5,
    weights: dict[str, float] | None = None,
    meta: dict[str, Any] | None = None,
) -> FusionResult:
    available = _available(scores)
    used_method = method
    probability: float | None = None

    if method == "stacking" and meta is not None and available:
        try:
            probability = stacking_vote(scores, meta)
        except Exception:  # noqa: BLE001 - откат к устойчивой стратегии
            probability = None
            used_method = "soft_voting"

    if probability is None:
        if method == "hard_voting" and available:
            probability = hard_vote(scores, threshold)
            used_method = "hard_voting"
        else:
            probability = weighted_soft_vote(scores, weights)
            used_method = "soft_voting"

    probability = max(0.0, min(1.0, float(probability)))

    if not available:
        verdict = Verdict.UNKNOWN
        confidence = 0.0
    elif probability >= threshold:
        verdict = Verdict.MANIPULATED
        confidence = probability
    else:
        verdict = Verdict.ORIGINAL
        confidence = 1.0 - probability

    return FusionResult(
        method=used_method,
        prob_fake=round(probability, 4),
        threshold=threshold,
        verdict=verdict,
        confidence=round(confidence, 4),
        per_detector=list(scores),
    )

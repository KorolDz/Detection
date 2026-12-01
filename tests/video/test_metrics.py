"""Тесты чистых метрик качества (app/evaluation/metrics.py)."""
from __future__ import annotations

import math

from media_verify.video.evaluation.metrics import accuracy, eer, evaluate, roc_auc


def test_perfect_separation():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    assert accuracy(labels, scores) == 1.0
    assert roc_auc(labels, scores) == 1.0
    e, _ = eer(labels, scores)
    assert e == 0.0


def test_inverted_separation_auc_zero():
    labels = [0, 0, 1, 1]
    scores = [0.9, 0.8, 0.2, 0.1]
    assert roc_auc(labels, scores) == 0.0


def test_roc_auc_ties_are_half():
    # все скоры равны -> AUC = 0.5
    assert roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_roc_auc_single_class_is_nan():
    assert math.isnan(roc_auc([1, 1, 1], [0.2, 0.6, 0.9]))


def test_eer_threshold_and_value():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.6, 0.9]
    e, thr = eer(labels, scores)
    assert 0.0 <= e <= 0.5
    assert 0.0 <= thr <= 1.0


def test_evaluate_returns_metrics_dict():
    metrics = evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    data = metrics.as_dict()
    assert set(data) == {"n", "accuracy", "roc_auc", "eer", "threshold"}
    assert data["n"] == 4

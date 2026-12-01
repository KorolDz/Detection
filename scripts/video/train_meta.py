"""Обучение мета-классификатора (stacking) поверх вероятностей ансамбля.

Идея: базовые детекторы дают свои P(fake), а логистическая регрессия учится
оптимально их комбинировать — это точнее простого среднего, если модели
систематически ошибаются по-разному.

Данные — размеченные видео:
    <data>/real/*.mp4
    <data>/fake/*.mp4

Пример:
    python scripts/video/train_meta.py --data data/val_celebdf --out data/video/weights/meta_stacking.joblib

После обучения укажите в config/models.yaml:
    fusion:
      method: stacking
      stacking_model: data/video/weights/meta_stacking.joblib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from media_verify.video.core.config import SUPPORTED_VIDEO_EXT, load_config  # noqa: E402
from media_verify.video.evaluation.metrics import evaluate  # noqa: E402
from media_verify.video.pipeline.orchestrator import VideoAnalyzer  # noqa: E402


def collect(analyzer: VideoAnalyzer, items: list[tuple[Path, int]]):
    rows: list[tuple[dict[str, float], int]] = []
    for index, (path, label) in enumerate(items, start=1):
        try:
            report = analyzer.analyze(path, save_evidence=False)
        except Exception as exc:  # noqa: BLE001
            print(f"[{index}/{len(items)}] {path.name}: ошибка {exc}", file=sys.stderr)
            continue
        probs = {
            score.detector_id: float(score.prob_fake)
            for score in report.fusion.per_detector
            if score.prob_fake is not None
        }
        if probs:
            rows.append((probs, label))
        print(f"[{index}/{len(items)}] {path.parent.name}/{path.name} -> {len(probs)} моделей")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение мета-классификатора (stacking)")
    parser.add_argument("--data", required=True, help="папка с real/ и fake/")
    parser.add_argument("--config", help="путь к models.yaml")
    parser.add_argument("--out", required=True, help="куда сохранить joblib")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    try:
        import joblib
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        print("Установите зависимости: pip install scikit-learn joblib", file=sys.stderr)
        return 1

    data = Path(args.data)
    items: list[tuple[Path, int]] = []
    for label_name, label in (("real", 0), ("fake", 1)):
        folder = data / label_name
        if folder.is_dir():
            files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_VIDEO_EXT)
            items.extend((p, label) for p in (files[: args.limit] if args.limit else files))
    if not items:
        print(f"Не найдено видео в {data} (ожидаются real/ и fake/)", file=sys.stderr)
        return 2

    analyzer = VideoAnalyzer(load_config(args.config))
    rows = collect(analyzer, items)
    if len(rows) < 10:
        print("Недостаточно данных для обучения мета-модели.", file=sys.stderr)
        return 1

    # оставляем признаки, присутствующие во всех наблюдениях
    feature_ids = sorted(set.intersection(*(set(probs) for probs, _ in rows)))
    if not feature_ids:
        print("Нет общих признаков у всех моделей.", file=sys.stderr)
        return 1
    usable = [(probs, label) for probs, label in rows if all(fid in probs for fid in feature_ids)]
    print(f"Признаки: {feature_ids}; наблюдений: {len(usable)}")

    x = [[probs[fid] for fid in feature_ids] for probs, _ in usable]
    y = [label for _, label in usable]

    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)

    self_scores = [float(model.predict_proba([row])[0][1]) for row in x]
    metrics = evaluate(y, self_scores)
    print(f"Мета-модель (in-sample): acc={metrics.accuracy:.4f} auc={metrics.roc_auc:.4f} "
          f"eer={metrics.eer:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_ids": feature_ids}, out)
    print(f"Сохранено: {out}")
    print("Включите в config/models.yaml: fusion.method: stacking, "
          f"fusion.stacking_model: {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

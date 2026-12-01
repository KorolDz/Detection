"""Оценка ансамбля на размеченном наборе видео или кропов лиц.

Ожидается структура:
    <data>/real/*.mp4      (видео)
    <data>/fake/*.mp4
или
    <data>/real/*.png      (готовые кропы лиц)
    <data>/fake/*.png

Считает Accuracy / ROC-AUC / EER как для ансамбля, так и для каждой модели
отдельно (in-dataset). Для кросс-датасетной оценки укажите --data с датасетом,
который модели не видели при обучении.

Пример:
    python scripts/video/evaluate.py --data data/test_celebdf --limit 100 --json-out reports/eval.json
    python scripts/video/evaluate.py --data data/eval_set/1000_videos/test --limit 300 --json-out reports/eval_face.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from media_verify.video.core.config import SUPPORTED_VIDEO_EXT, load_config  # noqa: E402
from media_verify.video.core.schemas import DetectorScore  # noqa: E402
from media_verify.video.evaluation.metrics import accuracy, evaluate  # noqa: E402
from media_verify.video.fusion.voting import fuse  # noqa: E402
from media_verify.video.pipeline.orchestrator import VideoAnalyzer  # noqa: E402

SUPPORTED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_files(data: Path, limit: int, seed: int = 0) -> tuple[list[tuple[Path, int]], bool]:
    """Собирает файлы из real/ и fake/. Второй элемент — «это папка с изображениями лиц».

    При limit > 0 файлы перемешиваются (с фиксированным seed), чтобы выборка была
    представительной: файлы в датасете часто сгруппированы по роликам.
    """
    import random

    items: list[tuple[Path, int]] = []
    rng = random.Random(seed)
    for label_name, label in (("real", 0), ("fake", 1)):
        folder = data / label_name
        if not folder.is_dir():
            continue
        files = sorted(
            p for p in folder.rglob("*")
            if p.suffix.lower() in SUPPORTED_VIDEO_EXT | SUPPORTED_IMAGE_EXT
        )
        if limit:
            rng.shuffle(files)
            files = files[:limit]
        items.extend((f, label) for f in files)
    is_image = bool(items) and all(p.suffix.lower() in SUPPORTED_IMAGE_EXT for p, _ in items)
    return items, is_image


def run_image_eval(
    analyzer: VideoAnalyzer, items: list[tuple[Path, int]], batch_size: int = 32
) -> list[tuple[Path, int, object]]:
    """Прогоняет детекторы по готовым кропам лиц батчами и голосует ансамблем."""
    import cv2

    cfg = analyzer.config.fusion
    meta = analyzer._load_meta()
    results: list[tuple[Path, int, object]] = []

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        images: list[tuple[Path, int, object]] = []
        for path, label in chunk:
            bgr = cv2.imread(str(path))
            if bgr is None:
                continue
            images.append((path, label, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if not images:
            continue

        per_det: dict[str, tuple[bool, str, list[float | None]]] = {}
        for detector in analyzer.detectors:
            available, reason = detector.is_available()
            if not available:
                per_det[detector.id] = (False, reason, [None] * len(images))
                continue
            faces = [cv2.resize(img, (detector.image_size, detector.image_size)) for _, _, img in images]
            try:
                probs = detector.predict_faces(faces)
                per_det[detector.id] = (True, "", [float(p) for p in probs])
            except Exception as exc:  # noqa: BLE001
                per_det[detector.id] = (False, str(exc), [None] * len(images))

        for i, (path, label, _) in enumerate(images):
            scores = []
            for detector in analyzer.detectors:
                available, reason, probs = per_det[detector.id]
                scores.append(
                    DetectorScore(
                        detector.id, detector.name, detector.dataset, available,
                        prob_fake=probs[i], frames_scored=1 if available else 0,
                        error=None if available else reason,
                    )
                )
            results.append((path, label, fuse(scores, method=cfg.method, threshold=cfg.threshold,
                                              weights=cfg.weights, meta=meta)))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Оценка ансамбля детекторов")
    parser.add_argument("--data", required=True, help="папка с real/ и fake/")
    parser.add_argument("--config", help="путь к models.yaml")
    parser.add_argument("--method", choices=["soft_voting", "hard_voting", "stacking"])
    parser.add_argument("--limit", type=int, default=0, help="макс. файлов на класс (0 = все)")
    parser.add_argument("--seed", type=int, default=0, help="seed перемешивания при выборке")
    parser.add_argument("--json-out", default="", help="куда сохранить метрики (JSON)")
    parser.add_argument("--scores-out", default="", help="куда сохранить per-sample скоры (JSON)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.method:
        config.fusion.method = args.method
    analyzer = VideoAnalyzer(config)

    items, is_image = collect_files(Path(args.data), args.limit, args.seed)
    if not items:
        print(f"Не найдено файлов в {args.data} (ожидаются real/ и fake/)", file=sys.stderr)
        return 2

    kind = "кропов лиц" if is_image else "видео"
    print(f"Объектов к оценке: {len(items)} ({kind})")
    labels: list[int] = []
    ens_scores: list[float] = []
    # для каждой модели — параллельные списки меток и оценок (только там, где модель дала ответ)
    per_detector: dict[str, tuple[list[int], list[float]]] = {}
    records: list[dict] = []

    if is_image:
        stream = run_image_eval(analyzer, items)
    else:
        def _video_stream():
            for path, label in items:
                try:
                    yield path, label, analyzer.analyze(path).fusion
                except Exception as exc:  # noqa: BLE001
                    print(f"{path.name}: ошибка {exc}", file=sys.stderr)

        stream = _video_stream()

    for index, (path, label, fusion) in enumerate(stream, start=1):
        labels.append(label)
        ens_scores.append(float(fusion.prob_fake))
        for score in fusion.per_detector:
            if score.prob_fake is not None:
                det_labels, det_scores = per_detector.setdefault(score.detector_id, ([], []))
                det_labels.append(label)
                det_scores.append(float(score.prob_fake))
        if args.scores_out:
            records.append({
                "path": path.name,
                "label": label,
                "ensemble": round(float(fusion.prob_fake), 6),
                "detectors": {
                    s.detector_id: (round(float(s.prob_fake), 6) if s.prob_fake is not None else None)
                    for s in fusion.per_detector
                },
            })
        print(f"[{index}/{len(items)}] {path.parent.name}/{path.name} "
              f"y={label} p_fake={fusion.prob_fake:.3f} -> {fusion.verdict.value}")

    if not labels:
        print("Не удалось получить ни одного результата.", file=sys.stderr)
        return 1

    ens_metrics = evaluate(labels, ens_scores)
    acc05 = accuracy(labels, ens_scores, 0.5)
    print("\n== Ансамбль ==")
    print(f"  n={ens_metrics.n} acc@EER={ens_metrics.accuracy:.4f} acc@0.5={acc05:.4f} "
          f"auc={ens_metrics.roc_auc:.4f} eer={ens_metrics.eer:.4f} thr={ens_metrics.threshold:.3f}")

    # Метрики по каждой модели — только на тех примерах, где модель дала ответ
    detector_metrics: dict[str, dict[str, float]] = {}
    for det_id, (det_labels, det_scores) in per_detector.items():
        m = evaluate(det_labels, det_scores)
        detector_metrics[det_id] = m.as_dict()
        print(f"  [{det_id}] n={m.n} acc={m.accuracy:.4f} auc={m.roc_auc:.4f} eer={m.eer:.4f}")

    payload = {
        "data": str(args.data),
        "method": config.fusion.method,
        "ensemble": ens_metrics.as_dict(),
        "per_detector": detector_metrics,
    }
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nМетрики сохранены: {out}")
    if args.scores_out:
        out = Path(args.scores_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print(f"Пер-примерные скоры сохранены: {out} ({len(records)} записей)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

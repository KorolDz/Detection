"""Оркестратор видео-пайплайна: загрузка → препроцессинг → детекторы → голосование."""
from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any, Callable
from uuid import uuid4

from ..core.config import EVIDENCE_DIR, PROJECT_ROOT, AppConfig, load_config
from ..core.schemas import DetectorScore, Modality, VideoReport
from ..detectors.base import Detector
from ..detectors.registry import build_detectors
from ..fusion.voting import fuse
from .face import FaceExtractor
from .intake import IntakeError, intake
from .sampling import select_indices

ProgressFn = Callable[[str, int, int], None]

MAX_EVIDENCE = 2  # сколько кадров-доказательств сохранять на видео


class VideoAnalyzer:
    def __init__(
        self,
        config: AppConfig | None = None,
        detectors: list[Detector] | None = None,
    ) -> None:
        self.config = config or load_config()
        self.detectors = detectors if detectors is not None else build_detectors(self.config.detectors)
        self.face_extractor = FaceExtractor(self.config.face.detector, self.config.face.margin)

    def describe_models(self) -> list[dict[str, Any]]:
        rows = []
        for detector in self.detectors:
            available, reason = detector.is_available()
            rows.append(
                {
                    "id": detector.id,
                    "name": detector.name,
                    "dataset": detector.dataset,
                    "type": detector.config.type,
                    "available": available,
                    "reason": reason,
                }
            )
        return rows

    def _load_meta(self) -> dict[str, Any] | None:
        """Загружает мета-классификатор для stacking, если он настроен и доступен."""
        if self.config.fusion.method != "stacking":
            return None
        raw_path = self.config.fusion.stacking_model
        if not raw_path:
            return None
        path = Path(raw_path) if Path(raw_path).is_absolute() else PROJECT_ROOT / raw_path
        if not path.is_file():
            return None
        try:
            import joblib
        except ImportError:
            return None
        bundle = joblib.load(path)
        if isinstance(bundle, dict) and "model" in bundle and "feature_ids" in bundle:
            return bundle
        return None

    def analyze(
        self, path: str | Path, progress: ProgressFn | None = None, save_evidence: bool = True
    ) -> VideoReport:
        import cv2

        media = intake(path, Modality.VIDEO)
        self._notify(progress, "Загрузка", 0, 1)

        capture = cv2.VideoCapture(str(media.path))
        if not capture.isOpened():
            capture.release()
            raise IntakeError("Не удалось открыть видео")

        try:
            frame_count = media.frame_count or int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            indices = select_indices(
                frame_count,
                strategy=self.config.sampling.strategy,
                frames_per_video=self.config.sampling.frames_per_video,
                fps=media.fps,
            )
            wanted = set(indices)
            target = self.config.sampling.frames_per_video or 24

            if wanted:
                def accept(position: int) -> bool:
                    return position in wanted
            else:
                # счётчик кадров/длительность неизвестны — берём примерно кадр в секунду
                stride = max(1, int(round(media.fps or 25.0)))

                def accept(position: int) -> bool:
                    return position % stride == 0

            sizes = sorted({detector.image_size for detector in self.detectors}) or [224]
            banks: dict[int, list[Any]] = {size: [] for size in sizes}
            positions: dict[int, list[int]] = {size: [] for size in sizes}

            index = 0
            sampled = 0
            while capture.isOpened() and sampled < target:
                ok, frame = capture.read()
                if not ok:
                    break
                if accept(index):
                    sampled += 1
                    self._notify(progress, "Препроцессинг (лица)", sampled, target)
                    boxes = self.face_extractor.detect(frame)
                    if boxes:
                        main_box = max(boxes, key=lambda b: b[2] * b[3])
                        for size in sizes:
                            crop = self.face_extractor.crop(frame, main_box, size)
                            if crop is not None:
                                banks[size].append(crop)
                                positions[size].append(index)
                index += 1
        finally:
            capture.release()

        if not sampled:
            raise IntakeError("В видео не удалось прочитать ни одного кадра")
        frames_with_face = len(set().union(*positions.values()))

        scores: list[DetectorScore] = []
        frame_scores: dict[int, list[float]] = {}
        for order, detector in enumerate(self.detectors, start=1):
            self._notify(progress, f"Детектор: {detector.name}", order, len(self.detectors))
            score, probs = self._run_detector(detector, banks.get(detector.image_size, []))
            scores.append(score)
            for frame_index, probability in zip(positions[detector.image_size], probs):
                frame_scores.setdefault(frame_index, []).append(probability)

        fusion = fuse(
            scores,
            method=self.config.fusion.method,
            threshold=self.config.fusion.threshold,
            weights=self.config.fusion.weights,
            meta=self._load_meta(),
        )

        issues = self._collect_issues(frames_with_face, scores)

        evidence: list[dict[str, Any]] = []
        if save_evidence and frame_scores:
            try:
                evidence = self._save_evidence(media.path, media.fps, frame_scores)
            except (OSError, cv2.error):
                issues.append("Не удалось сохранить кадры отчёта.")

        return VideoReport(
            media=media,
            fusion=fusion,
            frames_sampled=sampled,
            frames_with_face=frames_with_face,
            issues=issues,
            evidence_frames=evidence,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def _run_detector(
        self, detector: Detector, faces: list[Any]
    ) -> tuple[DetectorScore, list[float]]:
        score = DetectorScore(detector.id, detector.name, detector.dataset, available=False)
        try:
            score.available, reason = detector.is_available()
        except Exception as exc:
            score.error = f"Ошибка загрузки: {exc}"
            return score, []
        if not score.available:
            score.error = reason
            return score, []
        if not faces:
            score.error = "Лица не найдены"
            return score, []
        try:
            probabilities = detector.predict_faces(faces)
            if len(probabilities) != len(faces) or any(not isfinite(p) or not 0 <= p <= 1 for p in probabilities):
                raise ValueError("Модель вернула несовместимые оценки")
        except Exception as exc:
            score.error = f"Ошибка инференса: {exc}"
            return score, []
        score.prob_fake = round(float(mean(probabilities)), 4)
        score.frames_scored = len(probabilities)
        return score, list(probabilities)

    @staticmethod
    def _save_evidence(
        video_path: Path, fps: float | None, frame_scores: dict[int, list[float]]
    ) -> list[dict[str, Any]]:
        """Сохраняет кадры с наибольшей вероятностью подделки как доказательства."""
        import cv2

        ranked = sorted(
            ((mean(scores), frame_index) for frame_index, scores in frame_scores.items()),
            key=lambda row: (-row[0], row[1]),
        )[:MAX_EVIDENCE]

        capture = cv2.VideoCapture(str(video_path))
        output_dir = EVIDENCE_DIR / uuid4().hex
        evidence: list[dict[str, Any]] = []
        try:
            for probability, frame_index in ranked:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                    continue
                ok, frame = capture.read()
                if not ok:
                    continue
                ok, image = cv2.imencode(".jpg", frame)
                if not ok:
                    continue
                output_dir.mkdir(parents=True, exist_ok=True)
                out_path = output_dir / f"frame-{frame_index}.jpg"
                out_path.write_bytes(image.tobytes())
                evidence.append(
                    {
                        "path": str(out_path),
                        "frame_index": frame_index,
                        "timestamp_seconds": round(frame_index / fps, 3) if fps else None,
                        "prob_fake": round(probability, 4),
                    }
                )
        finally:
            capture.release()
        return evidence

    @staticmethod
    def _collect_issues(frames_with_face: int, scores: list[DetectorScore]) -> list[str]:
        issues: list[str] = []
        if frames_with_face == 0:
            issues.append("В видео не обнаружены лица — анализ содержательных признаков невозможен.")
        for score in scores:
            if not score.available:
                issues.append(f"Модель «{score.detector_name}» не использована: {score.error}.")
            elif score.prob_fake is None:
                issues.append(f"Модель «{score.detector_name}» не дала результат: {score.error}.")
        return issues

    @staticmethod
    def _notify(progress: ProgressFn | None, stage: str, done: int, total: int) -> None:
        if progress is not None:
            progress(stage, done, max(total, 1))

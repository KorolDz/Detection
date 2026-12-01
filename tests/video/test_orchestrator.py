"""Тесты оркестратора на заглушках (без тяжёлых моделей и реальных лиц)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from media_verify.video.core.config import AppConfig, FaceConfig, FusionConfig, SamplingConfig
from media_verify.video.core.schemas import DetectorConfig, Verdict
from media_verify.video.detectors.base import Detector
from media_verify.video.pipeline import orchestrator as orch_mod
from media_verify.video.pipeline.orchestrator import VideoAnalyzer

cv2 = pytest.importorskip("cv2")

class StubDetector(Detector):
    def __init__(self, detector_id: str, probs: list[float]) -> None:
        super().__init__(
            DetectorConfig(id=detector_id, name=detector_id, type="stub", dataset="fake-set")
        )
        self._probs = probs
        self._cursor = 0

    @property
    def image_size(self) -> int:
        return 8

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def predict_faces(self, faces):
        out = [self._probs[(self._cursor + k) % len(self._probs)] for k in range(len(faces))]
        self._cursor += len(faces)
        return out


class StubFaceExtractor:
    """Всегда «находит» одно лицо, чтобы проверить путь с кадрами-доказательствами."""

    def __init__(self, size: int = 8) -> None:
        self.size = size

    def detect(self, frame):
        return [(0, 0, 10, 10)]

    def crop(self, frame, box, image_size):
        return np.zeros((image_size, image_size, 3), dtype=np.uint8)


def _make_video(path, frames: int = 10) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 32))
    for _ in range(frames):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()


def _config() -> AppConfig:
    return AppConfig(
        sampling=SamplingConfig(frames_per_video=8, strategy="uniform"),
        face=FaceConfig(detector="haar", margin=0.2),
        fusion=FusionConfig(method="soft_voting", threshold=0.5, weights={}),
        detectors=[],
    )


def test_analyze_produces_manipulated_verdict_and_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    clip = tmp_path / "clip.mp4"
    _make_video(clip)

    fake_det = StubDetector("fake_det", [0.9, 0.8, 0.95])
    real_det = StubDetector("real_det", [0.1, 0.2, 0.15])
    analyzer = VideoAnalyzer(config=_config(), detectors=[fake_det, real_det])
    analyzer.face_extractor = StubFaceExtractor()

    report = analyzer.analyze(clip)

    assert report.frames_with_face > 0
    assert report.fusion.verdict is Verdict.MANIPULATED
    assert report.fusion.prob_fake > 0.5
    # кадры-доказательства сохранены на диск
    assert len(report.evidence_frames) == 2
    assert report.evidence_frames[0]["prob_fake"] >= report.evidence_frames[1]["prob_fake"]
    for frame in report.evidence_frames:
        assert Path(frame["path"]).is_file()
        assert frame["timestamp_seconds"] == frame["frame_index"] / 5


def test_analyze_original_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    clip = tmp_path / "clip.mp4"
    _make_video(clip)

    analyzer = VideoAnalyzer(config=_config(), detectors=[StubDetector("real_det", [0.05, 0.1])])
    analyzer.face_extractor = StubFaceExtractor()

    report = analyzer.analyze(clip)
    assert report.fusion.verdict is Verdict.ORIGINAL


def test_no_faces_yields_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    clip = tmp_path / "clip.mp4"
    _make_video(clip)

    analyzer = VideoAnalyzer(config=_config(), detectors=[StubDetector("det", [0.9])])

    class NoFace:
        def detect(self, frame):
            return []

        def crop(self, frame, box, image_size):  # pragma: no cover - не вызывается
            return None

    analyzer.face_extractor = NoFace()
    report = analyzer.analyze(clip)
    assert report.frames_with_face == 0
    assert report.fusion.verdict is Verdict.UNKNOWN
    assert report.evidence_frames == []


def test_unavailable_models_yield_unknown(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _make_video(clip)
    missing = StubDetector("missing", [0.9])
    monkeypatch.setattr(missing, "is_available", lambda: (False, "Файл весов не найден"))
    analyzer = VideoAnalyzer(config=_config(), detectors=[missing])
    analyzer.face_extractor = StubFaceExtractor()

    report = analyzer.analyze(clip)

    assert report.frames_with_face > 0
    assert report.fusion.verdict is Verdict.UNKNOWN
    assert not report.fusion.per_detector[0].available
    assert "Файл весов не найден" in report.issues[0]
    assert report.evidence_frames == []


def test_failed_detector_preserves_other_scores(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    _make_video(clip)
    broken = StubDetector("broken", [float("nan")])
    healthy = StubDetector("healthy", [0.9])
    analyzer = VideoAnalyzer(config=_config(), detectors=[broken, healthy])
    analyzer.face_extractor = StubFaceExtractor()

    report = analyzer.analyze(clip, save_evidence=False)

    assert report.fusion.verdict is Verdict.MANIPULATED
    assert report.fusion.prob_fake == 0.9
    assert report.fusion.per_detector[0].prob_fake is None
    assert "несовместимые оценки" in report.issues[0]


class _DummyMeta:
    """Тривиальная мета-модель (на уровне модуля, чтобы joblib мог её сериализовать)."""

    def predict_proba(self, features):
        return [[0.5, 0.5]]


def test_load_meta_missing_when_not_stacking():
    analyzer = VideoAnalyzer(config=_config(), detectors=[])
    assert analyzer._load_meta() is None


def test_load_meta_from_joblib(tmp_path):
    import joblib

    path = tmp_path / "meta.joblib"
    joblib.dump({"model": _DummyMeta(), "feature_ids": ["a", "b"]}, path)

    config = _config()
    config.fusion.method = "stacking"
    config.fusion.stacking_model = str(path)
    analyzer = VideoAnalyzer(config=config, detectors=[])
    meta = analyzer._load_meta()
    assert meta is not None
    assert meta["feature_ids"] == ["a", "b"]


def test_load_meta_missing_file():
    config = _config()
    config.fusion.method = "stacking"
    config.fusion.stacking_model = "weights/does_not_exist.joblib"
    analyzer = VideoAnalyzer(config=config, detectors=[])
    assert analyzer._load_meta() is None

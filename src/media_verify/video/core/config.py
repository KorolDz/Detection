"""Загрузка конфигурации проекта и константы путей."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...config import PROJECT_ROOT, VIDEO_EXTENSIONS
from .schemas import DetectorConfig

EVIDENCE_DIR = PROJECT_ROOT / "data" / "video" / "evidence"
HF_CACHE_DIR = PROJECT_ROOT / "data" / "video" / "hf-cache"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "models.yaml"

SUPPORTED_VIDEO_EXT = set(VIDEO_EXTENSIONS)
SUPPORTED_AUDIO_EXT = {".wav", ".mp3"}


@dataclass
class SamplingConfig:
    frames_per_video: int = 24
    strategy: str = "uniform"
    max_faces_per_frame: int = 1


@dataclass
class FaceConfig:
    detector: str = "mtcnn"
    margin: float = 0.2


@dataclass
class FusionConfig:
    method: str = "soft_voting"
    threshold: float = 0.5
    weights: dict[str, float] = field(default_factory=dict)
    stacking_model: str = ""  # путь к joblib мета-модели (для method: stacking)


@dataclass
class AppConfig:
    sampling: SamplingConfig
    face: FaceConfig
    fusion: FusionConfig
    detectors: list[DetectorConfig]
    raw: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Читает YAML-реестр моделей и возвращает типизированную конфигурацию."""
    import yaml  # локальный импорт: конфиг нужен не всем тестам

    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    sampling_raw = raw.get("sampling", {}) or {}
    face_raw = raw.get("face", {}) or {}
    fusion_raw = raw.get("fusion", {}) or {}

    detectors = [
        DetectorConfig(
            id=item["id"],
            name=item.get("name", item["id"]),
            type=item["type"],
            dataset=item.get("dataset", "unknown"),
            enabled=bool(item.get("enabled", True)),
            params=dict(item.get("params", {}) or {}),
        )
        for item in (raw.get("detectors", []) or [])
    ]

    return AppConfig(
        sampling=SamplingConfig(
            frames_per_video=int(sampling_raw.get("frames_per_video", 24)),
            strategy=str(sampling_raw.get("strategy", "uniform")),
            max_faces_per_frame=int(sampling_raw.get("max_faces_per_frame", 1)),
        ),
        face=FaceConfig(
            detector=str(face_raw.get("detector", "mtcnn")),
            margin=float(face_raw.get("margin", 0.2)),
        ),
        fusion=FusionConfig(
            method=str(fusion_raw.get("method", "soft_voting")),
            threshold=float(fusion_raw.get("threshold", 0.5)),
            weights=dict(fusion_raw.get("weights", {}) or {}),
            stacking_model=str(fusion_raw.get("stacking_model", "") or ""),
        ),
        detectors=detectors,
        raw=raw,
    )

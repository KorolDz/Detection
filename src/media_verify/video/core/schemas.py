"""Доменные модели (dataclasses) — общий язык между слоями системы.

Схемы не зависят от тяжёлых библиотек (torch/opencv), чтобы их могли
использовать и UI, и тесты, и будущий аудио-модуль.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class Modality(str, Enum):
    VIDEO = "video"
    AUDIO = "audio"


class Verdict(str, Enum):
    ORIGINAL = "original"
    MANIPULATED = "manipulated"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DetectorConfig:
    """Описание одного детектора из реестра (config/models.yaml)."""

    id: str
    name: str
    type: str  # hf_classifier | timm_classifier
    dataset: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectorScore:
    """Результат одной модели по всему видео."""

    detector_id: str
    detector_name: str
    dataset: str
    available: bool
    prob_fake: float | None = None
    frames_scored: int = 0
    error: str | None = None


@dataclass
class FusionResult:
    """Итог голосования ансамбля."""

    method: str
    prob_fake: float
    threshold: float
    verdict: Verdict
    confidence: float
    per_detector: list[DetectorScore] = field(default_factory=list)


@dataclass
class MediaInfo:
    """Метаданные входного файла."""

    path: Path
    sha256: str
    modality: Modality
    container: str
    size_bytes: int
    duration_sec: float | None = None
    fps: float | None = None
    frame_count: int | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class VideoReport:
    """Полный отчёт по одному видеофайлу."""

    media: MediaInfo
    fusion: FusionResult
    frames_sampled: int = 0
    frames_with_face: int = 0
    issues: list[str] = field(default_factory=list)
    evidence_frames: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""

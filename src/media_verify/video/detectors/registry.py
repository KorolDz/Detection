"""Фабрика детекторов по типу из реестра моделей."""
from __future__ import annotations

from ..core.schemas import DetectorConfig
from .base import Detector


def build_detector(config: DetectorConfig) -> Detector:
    if config.type == "hf_classifier":
        from .hf_classifier import HFClassifierDetector

        return HFClassifierDetector(config)
    if config.type == "timm_classifier":
        from .timm_classifier import TimmClassifierDetector

        return TimmClassifierDetector(config)
    raise ValueError(f"Неизвестный тип детектора: {config.type!r}")


def build_detectors(configs: list[DetectorConfig], only_enabled: bool = True) -> list[Detector]:
    detectors: list[Detector] = []
    for config in configs:
        if only_enabled and not config.enabled:
            continue
        detectors.append(build_detector(config))
    return detectors

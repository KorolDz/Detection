"""Базовый контракт детектора.

Один и тот же интерфейс используют и видео-детекторы, и будущие аудио-детекторы,
поэтому ансамбль и оркестратор ничего не знают о внутреннем устройстве модели.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..core.schemas import DetectorConfig

if TYPE_CHECKING:  # аннотации не требуют numpy в рантайме
    import numpy as np


class Detector(ABC):
    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.id = config.id
        self.name = config.name
        self.dataset = config.dataset

    @property
    @abstractmethod
    def image_size(self) -> int:
        """Сторона квадратного кропа лица, который ожидает модель."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Вернуть (доступен, причина_недоступности)."""

    @abstractmethod
    def predict_faces(self, faces: "list[np.ndarray]") -> list[float]:
        """Вероятности фальсификации [0..1] для списка RGB-кропов лиц."""

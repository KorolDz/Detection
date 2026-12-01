"""Детектор для «своих» моделей, обученных на Kaggle/Colab (timm + .pth).

Формат весов: state_dict модели timm с классификационной головой на 2 класса
(или на 1 класс с сигмоидой). Точную архитектуру и индекс класса «fake»
задаются в реестре моделей (config/models.yaml).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..core.config import PROJECT_ROOT
from ..core.schemas import DetectorConfig
from .base import Detector

if TYPE_CHECKING:
    import numpy as np


class TimmClassifierDetector(Detector):
    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config)
        params = config.params
        self._arch = str(params.get("arch", "efficientnet_b4"))
        raw_path = params.get("weights_path")
        self._weights_path = (PROJECT_ROOT / raw_path) if raw_path else None
        self._image_size = int(params.get("image_size", 224))
        self._fake_index = int(params.get("fake_index", 0))
        self._binary = bool(params.get("binary", False))  # один выход + sigmoid
        self._model = None
        self._torch = None
        self._mean = None
        self._std = None

    @property
    def image_size(self) -> int:
        return self._image_size

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import timm  # noqa: F401
        except ImportError as exc:
            return False, f"Не установлена зависимость: {exc.name}"
        if self._weights_path is None:
            return False, "Не задан путь к весам"
        if not self._weights_path.is_file():
            return False, f"Файл весов не найден: {self._weights_path}"
        return True, ""

    def _load_state_dict(self):
        torch = self._torch
        checkpoint = torch.load(self._weights_path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    return checkpoint[key]
        return checkpoint

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import timm
        import torch

        self._torch = torch
        num_classes = 1 if self._binary else 2
        model = timm.create_model(self._arch, pretrained=False, num_classes=num_classes)
        state_dict = self._load_state_dict()
        model.load_state_dict(state_dict)
        model.eval()

        data_config = timm.data.resolve_data_config({}, model=model)
        self._mean = data_config.get("mean", (0.485, 0.456, 0.406))
        self._std = data_config.get("std", (0.229, 0.224, 0.225))
        self._model = model

    def _preprocess(self, faces: "list[np.ndarray]"):
        import numpy as np
        import torch

        batch = np.stack([face.astype("float32") / 255.0 for face in faces], axis=0)
        batch = np.transpose(batch, (0, 3, 1, 2))  # NHWC -> NCHW
        mean = np.array(self._mean, dtype="float32").reshape(1, 3, 1, 1)
        std = np.array(self._std, dtype="float32").reshape(1, 3, 1, 1)
        batch = (batch - mean) / std
        return torch.from_numpy(batch)

    def predict_faces(self, faces: "list[np.ndarray]") -> list[float]:
        if not faces:
            return []
        self._ensure_loaded()
        torch = self._torch
        with torch.no_grad():
            inputs = self._preprocess(faces)  # NCHW
            logits = self._model(inputs)
            if self._binary:
                probs = torch.sigmoid(logits).reshape(-1)
            else:
                probs = torch.softmax(logits, dim=-1)[:, self._fake_index]
        return [float(value) for value in probs]

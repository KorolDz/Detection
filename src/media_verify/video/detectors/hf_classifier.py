"""Детектор на базе HuggingFace transformers (готовые модели).

Используется для предобученных глубоких классификаторов изображений лиц.
Индекс класса «фальшивка» определяется по именам меток в конфиге модели,
что делает адаптер независимым от порядка классов.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.config import HF_CACHE_DIR
from ..core.schemas import DetectorConfig
from .base import Detector

if TYPE_CHECKING:
    import numpy as np

DEFAULT_FAKE_LABELS = ["fake", "deepfake", "ai", "spoof", "manipulated", "artificial"]
DEFAULT_REAL_LABELS = ["real", "original", "authentic", "genuine", "natural"]
MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


class HFClassifierDetector(Detector):
    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config)
        params = config.params
        self.model_id: str = str(params.get("model_id", ""))
        self._image_size = int(params.get("image_size", 224))
        self._fake_labels = [s.lower() for s in params.get("fake_labels", DEFAULT_FAKE_LABELS)]
        self._real_labels = [s.lower() for s in params.get("real_labels", DEFAULT_REAL_LABELS)]
        self._processor = None
        self._model = None
        self._torch = None
        self._fake_index: int | None = None

    @property
    def image_size(self) -> int:
        return self._image_size

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            from huggingface_hub import try_to_load_from_cache
        except ImportError as exc:
            return False, f"Не установлена зависимость: {exc.name}"
        if not self.model_id:
            return False, "Не задан параметр model_id"
        if any(not isinstance(try_to_load_from_cache(self.model_id, name, cache_dir=HF_CACHE_DIR), str)
               for name in MODEL_FILES):
            return False, "Скачайте веса ViT командой python scripts/video/download_models.py"
        return True, ""

    def _resolve_fake_index(self, id2label: dict) -> int:
        for raw_index, label in (id2label or {}).items():
            name = str(label).lower()
            if any(key in name for key in self._fake_labels):
                return int(raw_index)
        for raw_index, label in (id2label or {}).items():
            name = str(label).lower()
            if any(key in name for key in self._real_labels):
                # если нашли «настоящее», фальшивка — противоположный класс
                return 1 - int(raw_index)
        raise ValueError(
            f"Не удалось определить класс «fake» в модели {self.model_id}: метки {id2label}"
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._torch = torch
        processor = AutoImageProcessor.from_pretrained(
            self.model_id, cache_dir=HF_CACHE_DIR, local_files_only=True, use_fast=False,
        )
        model = AutoModelForImageClassification.from_pretrained(
            self.model_id, cache_dir=HF_CACHE_DIR, local_files_only=True, use_safetensors=True,
        )
        self._fake_index = self._resolve_fake_index(model.config.id2label)
        self._processor = processor
        self._model = model.eval()

    def predict_faces(self, faces: "list[np.ndarray]") -> list[float]:
        if not faces:
            return []
        self._ensure_loaded()
        torch = self._torch
        with torch.no_grad():
            inputs = self._processor(images=list(faces), return_tensors="pt")
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[:, self._fake_index]
        return [float(value) for value in probs]

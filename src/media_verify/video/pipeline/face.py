"""Детекция и подготовка лиц к подаче в модели.

Основной детектор — MTCNN (TensorFlow), резервный — Haar cascade из OpenCV
(не требует дополнительных зависимостей). Детекция выполняется один раз на кадр,
кроп формируется отдельно под каждый размер входа модели.
"""
from __future__ import annotations

import numpy as np

Box = tuple[int, int, int, int]


class FaceExtractor:
    def __init__(self, detector: str = "mtcnn", margin: float = 0.2) -> None:
        self.detector = detector
        self.margin = margin
        self._mtcnn = None
        self._haar = None
        self._mtcnn_failed = False

    def _get_mtcnn(self):
        if self._mtcnn is not None or self._mtcnn_failed:
            return self._mtcnn
        try:
            from mtcnn import MTCNN

            self._mtcnn = MTCNN(device="CPU:0")
        except ImportError:
            self._mtcnn_failed = True
            self._mtcnn = None
        return self._mtcnn

    def _get_haar(self):
        if self._haar is None:
            import cv2

            cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(
                getattr(cv2, "objdetect", None), "CascadeClassifier", None
            )
            data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
            if cascade_cls is None or data_dir is None:
                self._haar = False  # в этой сборке OpenCV каскады недоступны
                return None
            cascade = cascade_cls(data_dir + "haarcascade_frontalface_default.xml")
            self._haar = cascade if not cascade.empty() else False
        return self._haar if self._haar is not False else None

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        """Найти лица на кадре; вернуть боксы (x, y, w, h)."""
        import cv2

        if self.detector == "mtcnn":
            mtcnn = self._get_mtcnn()
            if mtcnn is not None:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = [tuple(int(value) for value in face["box"])
                          for face in mtcnn.detect_faces(frame_rgb)
                          if face["confidence"] >= 0.9]
                if result:
                    return result

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade = self._get_haar()
        if cascade is None:
            return []
        faces = cascade.detectMultiScale(gray, 1.2, 5)
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

    def crop(self, frame_bgr: np.ndarray, box: Box, image_size: int) -> np.ndarray | None:
        """Кроп лица по боксу с отступом, приведённый к RGB image_size×image_size."""
        import cv2

        height, width = frame_bgr.shape[:2]
        x, y, w, h = box
        dx = int(w * self.margin)
        dy = int(h * self.margin)
        left = max(0, x - dx)
        top = max(0, y - dy)
        right = min(width, x + w + dx)
        bottom = min(height, y + h + dy)
        if right <= left or bottom <= top:
            return None
        crop = frame_bgr[top:bottom, left:right]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, (image_size, image_size))
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    def extract(
        self, frame_bgr: np.ndarray, image_size: int, max_faces: int = 1
    ) -> list[np.ndarray]:
        """Удобный путь: найти лица и вернуть кропы (крупнейшие первыми)."""
        boxes = sorted(self.detect(frame_bgr), key=lambda b: b[2] * b[3], reverse=True)
        crops: list[np.ndarray] = []
        for box in boxes[:max_faces]:
            crop = self.crop(frame_bgr, box, image_size)
            if crop is not None:
                crops.append(crop)
        return crops

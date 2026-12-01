"""Приём и валидация входных медиафайлов: формат, хэш, метаданные."""
from __future__ import annotations

import hashlib
from math import isfinite
from pathlib import Path

from ..core.config import SUPPORTED_AUDIO_EXT, SUPPORTED_VIDEO_EXT
from ..core.schemas import MediaInfo, Modality


class IntakeError(ValueError):
    """Входной файл не прошёл проверку."""


def detect_modality(path: str | Path) -> Modality:
    ext = Path(path).suffix.lower()
    if ext in SUPPORTED_VIDEO_EXT:
        return Modality.VIDEO
    if ext in SUPPORTED_AUDIO_EXT:
        return Modality.AUDIO
    supported = ", ".join(sorted(SUPPORTED_VIDEO_EXT | SUPPORTED_AUDIO_EXT))
    raise IntakeError(f"Неподдерживаемый формат {ext!r}. Поддерживаются: {supported}")


def compute_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: str | Path) -> dict:
    """Метаданные видео через OpenCV (пустой словарь, если cv2 недоступен)."""
    try:
        import cv2
    except ImportError:
        return {}
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return {}
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()

    fps = float(fps) if isfinite(fps) and fps > 0 else None
    duration = (frame_count / fps) if (fps and frame_count) else None
    return {
        "fps": fps,
        "frame_count": frame_count or None,
        "width": width or None,
        "height": height or None,
        "duration_sec": duration,
    }


def intake(path: str | Path, modality: Modality | None = None) -> MediaInfo:
    file_path = Path(path)
    if not file_path.is_file():
        raise IntakeError(f"Файл не найден: {file_path}")

    resolved_modality = modality or detect_modality(file_path)
    info = MediaInfo(
        path=file_path,
        sha256=compute_sha256(file_path),
        modality=resolved_modality,
        container=file_path.suffix.lower().lstrip("."),
        size_bytes=file_path.stat().st_size,
    )

    if resolved_modality is Modality.VIDEO:
        meta = probe_video(file_path)
        info.fps = meta.get("fps")
        info.frame_count = meta.get("frame_count")
        info.width = meta.get("width")
        info.height = meta.get("height")
        info.duration_sec = meta.get("duration_sec")

    return info

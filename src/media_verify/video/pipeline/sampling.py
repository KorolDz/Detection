"""Выбор кадров для анализа (сэмплинг)."""
from __future__ import annotations


def uniform_indices(frame_count: int, frames_per_video: int) -> list[int]:
    """Равномерно распределённые индексы кадров по всему видео."""
    if frame_count <= 0 or frames_per_video <= 0:
        return []
    count = min(frames_per_video, frame_count)
    if count == 1:
        return [frame_count // 2]
    step = frame_count / count
    indices = {min(frame_count - 1, int(round(i * step))) for i in range(count)}
    return sorted(indices)


def fps_interval_indices(
    frame_count: int, fps: float, interval_sec: float = 1.0
) -> list[int]:
    """Индексы кадров с заданным временным шагом (по одной секунде по умолчанию)."""
    if frame_count <= 0 or not fps or fps <= 0 or interval_sec <= 0:
        return []
    step = max(1, int(round(fps * interval_sec)))
    return list(range(0, frame_count, step))


def select_indices(
    frame_count: int,
    strategy: str = "uniform",
    frames_per_video: int = 24,
    fps: float | None = None,
) -> list[int]:
    if strategy == "fps_interval" and fps:
        indices = fps_interval_indices(frame_count, fps)
        if indices:
            return indices
    return uniform_indices(frame_count, frames_per_video)

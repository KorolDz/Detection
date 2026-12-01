"""Decode media locally with FFmpeg; uploaded bytes never leave the process."""

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np

from .config import SAMPLE_RATE, SUPPORTED_EXTENSIONS, VIDEO_EXTENSIONS


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    duration: float
    source_kind: str


class MediaError(ValueError):
    pass


class NoAudioTrack(MediaError):
    pass


def has_audio_track(path: Path) -> bool | None:
    """Return None when FFprobe cannot determine whether the first audio stream exists."""
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index",
             "-of", "csv=p=0", str(path)],
            capture_output=True, check=False, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bool(probe.stdout.strip()) if probe.returncode == 0 else None


def decode_media(path: str | Path, max_seconds: int = 20 * 60, *, sample_rate: int = SAMPLE_RATE) -> AudioData:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise MediaError(f"Неподдерживаемый формат: {path.suffix or 'без расширения'}")
    if not path.is_file():
        raise MediaError("Файл не найден")
    probe = None
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, check=False, timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    if probe is not None and probe.returncode == 0:
        try:
            duration = float(probe.stdout.decode("ascii", errors="ignore").strip())
        except ValueError:
            duration = None
        if duration is not None and duration > max_seconds:
            raise MediaError(f"Файл длиннее лимита {max_seconds // 60} минут")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-t", str(max_seconds + 1), "-f", "f32le", "pipe:1",
    ]
    try:
        process = subprocess.run(command, capture_output=True, check=False, timeout=max(90, max_seconds * 3))
    except FileNotFoundError as exc:
        raise MediaError("FFmpeg не найден. Установите FFmpeg и добавьте его в PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError("Превышено время декодирования файла") from exc
    if process.returncode != 0:
        message = process.stderr.decode("utf-8", errors="replace").strip()
        if "matches no streams" in message or "Stream map" in message:
            raise NoAudioTrack("В файле нет звуковой дорожки")
        raise MediaError(f"Не удалось декодировать файл: {message[-350:]}")
    samples = np.frombuffer(process.stdout, dtype="<f4").copy()
    if samples.size == 0:
        raise NoAudioTrack("В файле нет звуковой дорожки")
    if samples.size > max_seconds * sample_rate:
        raise MediaError(f"Файл длиннее лимита {max_seconds // 60} минут")
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    source_kind = "video" if path.suffix.lower() in VIDEO_EXTENSIONS else "audio"
    return AudioData(samples, sample_rate, samples.size / sample_rate, source_kind)


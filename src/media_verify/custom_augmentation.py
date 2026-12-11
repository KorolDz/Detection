"""Training-time channel perturbations and repeatable codec stress cases."""

import subprocess

import numpy as np
import torch
from torch.nn.functional import interpolate

from .config import SAMPLE_RATE

CODECS = {"mp3": ("libmp3lame", "48k", "mp3"), "aac": ("aac", "40k", "adts")}


def perturb_channels(waveform: torch.Tensor) -> torch.Tensor:
    """Apply random EQ and bandwidth changes independently of the class label."""
    count, length = waveform.shape
    options = torch.rand((count, 9), device=waveform.device)
    spectrum = torch.fft.rfft(waveform.float())
    freq = torch.fft.rfftfreq(length, d=1 / SAMPLE_RATE, device=waveform.device)
    # Broad EQ changes scale neighboring bins together.
    gains_db = (options[:, :6] - 0.5) * 12
    eq_db = interpolate(gains_db.unsqueeze(1), size=freq.numel(), mode="linear", align_corners=True).squeeze(1)
    cutoff = 4_800 + options[:, 6:7] * 3_200
    rolloff = ((freq - cutoff) / 1_100).clamp(0, 1)
    bandwidth_db = -36 * rolloff * (options[:, 7:8] < 0.6)
    response = torch.exp((eq_db + bandwidth_db) * (np.log(10) / 20))
    filtered = torch.fft.irfft(spectrum * response, n=length)
    return torch.where(options[:, 8:9] < 0.7, filtered, waveform)


def reencode_audio(waveform: np.ndarray, codec: str, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    encoder, bitrate, container = ("libopus", "64k", "ogg") if codec == "opus" else CODECS[codec]
    common = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-nostdin"]
    pcm = ["-f", "f32le", "-ar", str(sample_rate), "-ac", "1"]
    codec_rate = ["-ar", "48000"] if codec == "opus" else []
    try:
        encoded = subprocess.run(
            [*common, *pcm, "-i", "pipe:0", *codec_rate, "-c:a", encoder, "-b:a", bitrate, "-f", container, "pipe:1"],
            input=waveform.astype("<f4", copy=False).tobytes(), capture_output=True, check=True, timeout=120,
        ).stdout
        decoded = subprocess.run(
            [*common, "-i", "pipe:0", *pcm, "pipe:1"], input=encoded,
            capture_output=True, check=True, timeout=120,
        ).stdout
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Не удалось перекодировать аудио в {codec}: {message}") from exc
    samples = np.frombuffer(decoded, dtype="<f4")[:waveform.size]
    if not samples.size:
        raise ValueError(f"Перекодирование в {codec} вернуло пустое аудио")
    return np.pad(samples, (0, waveform.size - samples.size))

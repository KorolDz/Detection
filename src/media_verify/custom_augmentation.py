"""Training-time channel perturbations and repeatable codec stress cases."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import interpolate

from .config import SAMPLE_RATE
from .custom_data import LABELS, Recording, read_waveform, stable_key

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


def _music_groups(rows: list[Recording], split: str) -> dict[str, list[Recording]]:
    return {label: sorted((row for row in rows if (row.domain, row.split, row.label) == ("music", split, label)),
                          key=lambda row: stable_key(row.sha256)) for label in LABELS}


def _cached_encoding(root: Path, row: Recording, codec: str, *, training: bool = False) -> Recording:
    _, bitrate, _ = CODECS[codec]
    cache = root / "codec-cache"
    if training:
        cache /= "training-12s"
    folder = cache / f"{codec}-{bitrate}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{row.sha256}.npy"
    if not target.is_file():
        waveform = read_waveform(root, row)
        if training and waveform.size > 12 * SAMPLE_RATE:
            length = 12 * SAMPLE_RATE
            last = waveform.size - length
            start = stable_key(row.sha256) % (last + 1)
            if np.std(waveform[start:start + length]) < 1e-5:
                start = max(0, min(last, int(np.argmax(np.abs(waveform))) - length // 2))
            waveform = waveform[start:start + length]
        audio = reencode_audio(waveform, codec)
        pcm = (np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2")
        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, pcm, allow_pickle=False)
        try:
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return replace(row, path=target.relative_to(root).as_posix())


def codec_recordings(root: Path, rows: list[Recording], split: str, per_class: int = 40) -> dict[str, list[Recording]]:
    """Use the same balanced musical recordings for clean, MP3 and AAC evaluation."""
    groups = _music_groups(rows, split)
    count = min(per_class, *(len(group) for group in groups.values()))
    selected = [row for group in groups.values() for row in group[:count]]

    def prepare(task) -> tuple[str, Recording]:
        codec, row = task
        return codec, _cached_encoding(root, row, codec)

    result = {"clean": selected, **{codec: [] for codec in CODECS}}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for codec, row in pool.map(prepare, ((codec, row) for codec in CODECS for row in selected)):
            result[codec].append(row)
    return result


def training_codec_variants(root: Path, rows: list[Recording]) -> dict[str, Recording]:
    groups = _music_groups(rows, "train")
    count = min(450, *(len(group) for group in groups.values()))
    tasks = [(("aac" if i % 3 == 2 else "mp3"), row)
             for group in groups.values() for i, row in enumerate(group[:count])]

    def prepare(task) -> Recording:
        codec, row = task
        return _cached_encoding(root, row, codec, training=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        return {row.sha256: row for row in pool.map(prepare, tasks)}

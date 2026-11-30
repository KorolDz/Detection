"""Local speech gating, author-compatible windows and file-level XLS-R inference."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import median
from threading import Lock

import numpy as np
import torch

from .config import SAMPLE_RATE
from .speech_models import NAMES, ROOT, VENDOR, digest_file, load_speech_model

WINDOW = 64_600
HOP = 32_300
_VAD_LOCK = Lock()
VAD_OPTIONS = dict(threshold=0.5, min_speech_duration_ms=250,
                   min_silence_duration_ms=200, speech_pad_ms=50)
PREPROCESS = {"version": 1, "sample_rate": SAMPLE_RATE, "window": WINDOW, "hop": HOP,
              "min_speech_samples": SAMPLE_RATE, "short_padding": "repeat", "wave_normalization": False,
              "aggregation": "median", "score": "negative_bonafide_logit_1",
              "vad": {"package": "silero-vad", "version": "6.2.3", **VAD_OPTIONS}}


@lru_cache(maxsize=1)
def vad_model():
    try:
        from silero_vad import load_silero_vad
    except ImportError as exc:
        raise ValueError("Установите зависимости проекта: pip install -e .") from exc
    return load_silero_vad(onnx=False).eval()


def preprocess_identity() -> tuple[dict, str]:
    from importlib.metadata import version
    import silero_vad

    if version("silero-vad") != "6.2.3":
        raise ValueError("Для воспроизводимого протокола требуется silero-vad==6.2.3")
    asset = Path(silero_vad.__file__).parent / "data/silero_vad.jit"
    specification = {**PREPROCESS, "vad_sha256": digest_file(asset), "code_sha256": {
        path.name: digest_file(path) for path in (Path(__file__), Path(__file__).with_name("speech_models.py"),
                                                *sorted(VENDOR.glob("*.py")))}}
    identity = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    return specification, identity


def speech_intervals(samples: np.ndarray) -> list[tuple[int, int]]:
    from silero_vad import get_speech_timestamps

    with _VAD_LOCK, torch.inference_mode():
        model = vad_model()
        model.reset_states()
        rows = get_speech_timestamps(torch.from_numpy(samples.astype(np.float32, copy=False)), model,
                                    sampling_rate=SAMPLE_RATE, **VAD_OPTIONS)
    return [(int(row["start"]), int(row["end"])) for row in rows]


def window_starts(length: int) -> list[int]:
    if length <= 0:
        return []
    if length <= WINDOW:
        return [0]
    starts = list(range(0, length - WINDOW + 1, HOP))
    if starts[-1] + WINDOW < length:
        starts.append(length - WINDOW)
    return starts


def repeat_window(samples: np.ndarray) -> np.ndarray:
    if not samples.size:
        raise ValueError("Пустое речевое окно")
    return np.tile(samples, (WINDOW + samples.size - 1) // samples.size)[:WINDOW].astype(np.float32, copy=False)


def score_waveform(samples: np.ndarray, scorer, *, intervals=None) -> dict:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Ожидается конечный моносигнал 16 кГц")
    intervals = speech_intervals(samples) if intervals is None and samples.size else (intervals or [])
    segments = []
    for start in window_starts(samples.size):
        end = min(start + WINDOW, samples.size)
        speech = sum(max(0, min(end, right) - max(start, left)) for left, right in intervals)
        eligible = speech >= SAMPLE_RATE
        raw = float(scorer(repeat_window(samples[start:end]))) if eligible else None
        if raw is not None and not np.isfinite(raw):
            raise ValueError("Модель вернула нечисловую оценку")
        segments.append({"start_seconds": start / SAMPLE_RATE, "end_seconds": end / SAMPLE_RATE,
                         "speech_seconds": speech / SAMPLE_RATE, "raw_score": raw,
                         "status": "ok" if eligible else "insufficient_speech"})
    scores = [row["raw_score"] for row in segments if row["raw_score"] is not None]
    return {"raw_score": median(scores) if scores else None, "segments": segments,
            "speech_duration_seconds": sum(right-left for left, right in intervals) / SAMPLE_RATE,
            "status": "ok" if scores else "insufficient_audio"}


def load_matching_calibration(path: Path, *, model_id: str, model_sha256: str,
                              preprocess_sha256: str) -> tuple[dict | None, str | None]:
    if not path.is_file():
        return None, None
    calibration = json.loads(path.read_text(encoding="utf-8"))
    expected = {"model_id": model_id, "model_sha256": model_sha256, "preprocess_sha256": preprocess_sha256}
    if calibration.get("version") != 1 or any(calibration.get(k) != v for k, v in expected.items()):
        return None, None
    required = ("slope", "intercept", "raw_threshold")
    if (not all(isinstance(calibration.get(k), (int, float)) and np.isfinite(calibration[k]) for k in required)
            or calibration["slope"] < 0 or not calibration.get("manifest_sha256")):
        raise ValueError("Повреждённая калибровка речевой модели")
    return calibration, digest_file(path)


def decision(raw: float | None, calibration: dict | None) -> dict:
    if raw is None or calibration is None:
        return {"probability": None, "calibrated": False, "threshold": None, "verdict": "inconclusive"}
    from scipy.special import expit
    probability = float(expit(calibration["intercept"] + calibration["slope"] * raw))
    return {"probability": probability, "calibrated": True, "threshold": calibration["raw_threshold"],
            "verdict": "suspected_fake" if raw >= calibration["raw_threshold"] else "no_signs_found"}


class SpeechEngine:
    """Own exactly one frozen network; callers release it before loading the next."""
    def __init__(self, model_id: str, *, root: Path = ROOT, device: str = "auto"):
        self.bundle = load_speech_model(model_id, root=root, device=device)
        self.specification, self.preprocess_sha256 = preprocess_identity()

    def score(self, samples: np.ndarray) -> dict:
        return score_waveform(samples, self.bundle.score)

    def close(self):
        self.bundle.close()


def analyze_speech(samples: np.ndarray, *, model_id: str = "auto", device: str = "auto",
                   root: Path = ROOT, calibration_path: Path | None = None) -> dict:
    engine = SpeechEngine(model_id, root=root, device=device)
    try:
        bundle = engine.bundle
        selection = None
        if model_id == "auto":
            selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
            if (selection.get("model_sha256") != bundle.model_sha256 or
                    selection.get("preprocess_sha256") != engine.preprocess_sha256):
                raise ValueError("Выбор модели устарел. Повторите calibrate-speech на зафиксированном протоколе.")
        scored = engine.score(samples)
        path = calibration_path or root / bundle.model_id / "calibration.json"
        calibration, calibration_sha = load_matching_calibration(Path(path), model_id=bundle.model_id,
            model_sha256=bundle.model_sha256, preprocess_sha256=engine.preprocess_sha256)
        if selection is not None and selection.get("calibration_sha256") != calibration_sha:
            calibration, calibration_sha = None, None
        result = {**scored, **decision(scored["raw_score"], calibration), "model": NAMES[bundle.model_id],
                  "speech_model": bundle.model_id, "model_sha256": bundle.model_sha256,
                  "preprocess_sha256": engine.preprocess_sha256, "calibration_sha256": calibration_sha,
                  "calibration_manifest_sha256": calibration["manifest_sha256"] if calibration else None,
                  "threshold_space": "raw_score", "sample_rate": SAMPLE_RATE,
                  "error": "Недостаточно речи для анализа" if scored["raw_score"] is None else None}
        if scored["raw_score"] is not None and calibration is None:
            result["decision_reason"] = "Нет калибровки для этой версии модели и обработки. Показан исходный балл."
        return result
    finally:
        engine.close()

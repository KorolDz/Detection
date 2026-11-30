"""Portable TensorFlow music-detector features, bundle and file inference."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d

from .config import PROJECT_ROOT
from .media import decode_media

RATE = 44_100
WINDOW = 12 * RATE
HOP = 6 * RATE
SHAPE = (64, 128, 2)
SEED = 42
ROOT = PROJECT_ROOT / "data/music-tf"
SOURCE = PROJECT_ROOT / "data/music-expanded"
REPORTS = PROJECT_ROOT / "reports/music-tf"
FEATURE_SPEC = {"version": 1, "sample_rate": RATE, "window_samples": WINDOW, "hop_samples": HOP,
                "fft": 2048, "frames": 128, "shape": list(SHAPE), "silence_rms": .001,
                "aggregation": "median_logit", "spectral_floor_db": -80, "peak_smoothing_bins": 17}


class MusicDeviceError(ValueError):
    pass


def file_hash(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tensorflow(device):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ValueError('Установите TensorFlow: python -m pip install -e ".[music-tf]"') from exc
    gpus = tf.config.list_physical_devices("GPU") if device != "cpu" else []
    if device == "cuda" and not gpus:
        raise MusicDeviceError("TensorFlow не видит CUDA GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass  # TensorFlow was initialized by an earlier request.
        return tf, "/GPU:0", "cuda", tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
    return tf, "/CPU:0", "cpu", "CPU"


def probe_gpu():
    tf, target, device, name = tensorflow("cuda")
    with tf.device(target):
        inputs = tf.ones((1, 8, 8, 1))
        kernel = tf.Variable(tf.ones((3, 3, 1, 2)))
        with tf.GradientTape() as tape:
            output = tf.nn.conv2d(inputs, kernel, 1, "VALID")
            loss = tf.reduce_sum(output)
        gradient = tape.gradient(loss, kernel)
    if "GPU:0" not in output.device or "GPU:0" not in gradient.device:
        raise MusicDeviceError("Свёртка или градиент TensorFlow не выполнены на GPU")
    return {"device": device, "device_name": name, "convolution": output.device, "gradient": gradient.device}


def window_starts(size):
    if size < WINDOW:
        return []
    tail = size - WINDOW
    starts = list(range(0, tail + 1, HOP))
    if starts[-1] != tail:
        starts.append(tail)
    return starts


FFT = FEATURE_SPEC["fft"]
FRAME_OFFSETS = np.linspace(0, WINDOW - FFT, FEATURE_SPEC["frames"], dtype=np.intp)
FRAME_INDICES = FRAME_OFFSETS[:, None] + np.arange(FFT, dtype=np.intp)
HANN = np.hanning(FFT).astype(np.float32)


def normalized(samples):
    return samples.astype(np.float32) / 32768 if samples.dtype.kind == "i" else np.asarray(samples, dtype=np.float32)


def spectral_features(window):
    if window.shape != (WINDOW,) or not np.isfinite(window).all():
        raise ValueError("Ожидалось конечное 12-секундное моноокно 44,1 кГц")
    window = normalized(window)
    if np.mean(window * window) < FEATURE_SPEC["silence_rms"] ** 2:
        return None
    power = np.abs(rfft(window[FRAME_INDICES] * HANN, axis=1)[:, :-1]) ** 2
    peak = power.max()
    if peak <= 0:
        return None
    level = np.clip(10 * np.log10(np.maximum(power / peak, 1e-8)), -80, 0)
    peaks = np.maximum(level - uniform_filter1d(level, size=17, axis=1), 0)
    pooled_level = level.reshape(64, 2, 128, 8).max(axis=(1, 3))
    pooled_peaks = peaks.reshape(64, 2, 128, 8).max(axis=(1, 3))
    return np.stack((pooled_level / 80 + 1, pooled_peaks / 80), axis=-1).astype(np.float16)


def extract_track(samples):
    result = []
    for start in window_starts(len(samples)):
        features = spectral_features(samples[start:start + WINDOW])
        result.append((start, features))
    return result


def model_inputs(cube, name):
    cube = np.asarray(cube, dtype=np.float32)
    if name == "logistic":
        return np.concatenate((cube.mean(axis=1).reshape(len(cube), -1), cube.std(axis=1).reshape(len(cube), -1)), axis=1)
    return cube


def predict(tf, target, model, cube, name, batch=32):
    with tf.device(target):
        result = np.concatenate([np.asarray(model(model_inputs(cube[i:i + batch], name), training=False)).reshape(-1)
                                 for i in range(0, len(cube), batch)]) if len(cube) else np.empty(0, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Музыкальная модель вернула нечисловой балл")
    return result


def verify_bundle(root):
    settings = root / "bundle/selection.json"
    if not settings.is_file():
        raise ValueError("Музыкальная модель не подготовлена. Выполните prepare-music-tf и train-music-tf.")
    selection = read_json(settings)
    weights = root / "bundle/model.keras"
    if (selection.get("version") != 1 or selection.get("preprocessing") != FEATURE_SPEC
            or selection.get("model") not in {"cnn", "logistic"}
            or not math.isfinite(selection["threshold"]) or not weights.is_file()
            or file_hash(weights) != selection.get("model_sha256")):
        raise ValueError("Несовместимые настройки или контрольная сумма музыкальной модели")
    return selection, weights


def load_bundle(root, tf, target):
    selection, weights = verify_bundle(root)
    with tf.device(target):
        model = tf.keras.models.load_model(weights, compile=False, safe_mode=True)
    expected = (None, 512) if selection["model"] == "logistic" else (None, *SHAPE)
    if model.input_shape != expected or model.output_shape != (None, 1):
        raise ValueError("Несовместимая форма входа или выхода музыкальной модели")
    return selection, model


def verdict(score, threshold, operational=True):
    if score is None or not operational:
        return "inconclusive"
    return "suspected_fake" if score >= threshold else "no_signs_found"


def analyze(path, root=ROOT, device="auto"):
    path = Path(path)
    tf, target, used, device_name = tensorflow(device)
    selection, model = load_bundle(root, tf, target)
    audio = decode_media(path, sample_rate=RATE)
    windows = extract_track(audio.samples)
    logits = iter(predict(tf, target, model, [x for _, x in windows if x is not None], selection["model"]))
    segments = [{"start_seconds": start / RATE, "end_seconds": (start + WINDOW) / RATE,
                 "raw_score": float(next(logits)) if features is not None else None,
                 "status": "ok" if features is not None else "silence"} for start, features in windows]
    scores = [row["raw_score"] for row in segments if row["raw_score"] is not None]
    raw = float(np.median(scores)) if scores else None
    status, error = "ok", None
    if not scores:
        status = "insufficient_audio"
        error = "Для анализа музыки нужно не менее 12 секунд звука." if not windows else "Во всех окнах тишина или слишком тихий звук."
    elif not selection["operational"]:
        status, error = "threshold_unavailable", "Рабочий порог не найден на валидации."
    return {"schema_version": 1, "mode": "music_tf", "analysis_type": "music", "model": "TensorFlow/Keras",
            "model_id": selection["model"], "model_sha256": selection["model_sha256"], "sha256": file_hash(path),
            "file_name": path.name, "source_kind": audio.source_kind, "duration_seconds": audio.duration,
            "sample_rate": RATE, "segments": segments, "raw_score": raw, "threshold": selection["threshold"],
            "device": used, "device_name": device_name, "status": status, "error": error,
            "calibrated": False, "probability": None,
            "verdict": verdict(raw, selection["threshold"], selection["operational"])}

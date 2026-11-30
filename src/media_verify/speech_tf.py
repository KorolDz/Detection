"""Frozen XLS-R features and local Keras inference for one audio or video file."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torchaudio

from .custom_sources import download
from .media import decode_media
from .speech_inference import preprocess_identity, score_waveform
from .speech_models import digest_file, write_json, xlsr_config
from .speech_tf_data import DATA

ENCODER_NAME = "wav2vec2_xlsr_300m.pth"
ENCODER_URL = f"https://download.pytorch.org/torchaudio/models/{ENCODER_NAME}"
LAYERS = (6, 12, 18, 24)
FEATURE_COUNT = len(LAYERS) * 2 * 1024
BATCH_SIZE = 12


def acquire_encoder(root):
    path = download(ENCODER_URL, root / "encoder" / ENCODER_NAME)
    provenance = path.with_name("provenance.json")
    identity = {"url": ENCODER_URL, "sha256": digest_file(path), "size": path.stat().st_size}
    if provenance.exists() and json.loads(provenance.read_text(encoding="utf-8")) != identity:
        raise ValueError("Контрольная сумма XLS-R-300M изменилась")
    if not provenance.exists():
        write_json(provenance, identity)
    return identity


def encoder_sha(root):
    path = root / "encoder" / ENCODER_NAME
    if not path.is_file():
        raise ValueError("Не найдены веса XLS-R-300M. Выполните prepare-speech-tf.")
    provenance = json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))
    sha = digest_file(path)
    if provenance != {"url": ENCODER_URL, "sha256": sha, "size": path.stat().st_size}:
        raise ValueError("Контрольная сумма XLS-R-300M изменилась")
    return sha


def extraction_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна для XLS-R. Укажите --device cpu.")
    return requested


def extraction_identity(sha, device):
    _, vad_sha = preprocess_identity()
    return {"encoder_sha256": sha, "vad_preprocess_sha256": vad_sha, "layers": list(LAYERS),
            "pooling": "per_window_mean_and_population_std", "waveform_normalization": "per_window_layer_norm",
            "precision": "amp_fp16" if device == "cuda" else "fp32", "batch_size": BATCH_SIZE,
            "torch": torch.__version__, "torchaudio": torchaudio.__version__,
            "feature_code_sha256": digest_file(Path(__file__))}


class FeatureEncoder:
    def __init__(self, root, device):
        self.device = device
        path = root / "encoder" / ENCODER_NAME
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            self.model = torchaudio.models.wav2vec2_model(**xlsr_config())
        self.model.load_state_dict(state, strict=True, assign=True)
        self.model.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def __call__(self, windows):
        if not len(windows):
            return np.empty((0, FEATURE_COUNT), dtype=np.float32)
        pieces = []
        for start in range(0, len(windows), BATCH_SIZE):
            waveforms = torch.from_numpy(np.stack(windows[start:start + BATCH_SIZE])).to(self.device)
            waveforms = torch.nn.functional.layer_norm(waveforms, (waveforms.shape[-1],))
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                layers, _ = self.model.extract_features(waveforms)
            stats = []
            for index in LAYERS:
                frames = layers[index - 1].float()
                std, mean = torch.std_mean(frames, dim=1, correction=0)
                stats.extend((mean, std))
            pieces.append(torch.cat(stats, dim=1).cpu().numpy())
        features = np.concatenate(pieces)
        if not np.isfinite(features).all():
            raise ValueError("XLS-R вернул нечисловые признаки")
        return features


def windows_for(samples):
    windows = []

    def collect(window):
        windows.append(window)
        return 0.

    return windows, score_waveform(samples, collect)


def keras_module():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ValueError("Установите TensorFlow: python -m pip install -e '.[speech-tf]'") from exc
    return tf


def window_logits(model, features):
    if not len(features):
        return np.empty(0, dtype=np.float32)
    tf = keras_module()
    with tf.device("/CPU:0"):
        scores = np.asarray(model(features, training=False)).reshape(-1)
    if len(scores) != len(features) or not np.isfinite(scores).all():
        raise ValueError("Классификатор Keras вернул несовместимые оценки")
    return scores


def identity_hash(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def save_array(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.save(handle, value, allow_pickle=False)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_bundle(root, device, *, manifest=None):
    selection = json.loads((root / "bundle/selection.json").read_text(encoding="utf-8"))
    name = selection.get("model")
    if selection.get("version") != 1 or name not in {"logistic", "mlp"}:
        raise ValueError("Несовместимая версия модели TensorFlow")
    if manifest is not None and selection["manifest_sha256"] != digest_file(manifest):
        raise ValueError("Модель TensorFlow обучена на другом манифесте")
    path = root / "bundle" / f"{name}.keras"
    if digest_file(path) != selection["model_sha256"]:
        raise ValueError("Контрольная сумма модели Keras изменилась")
    sha = encoder_sha(root)
    identity = extraction_identity(sha, device)
    # CPU and GPU use the same feature definition and different supported arithmetic.
    if {**identity, "precision": selection["extraction"]["precision"]} != selection["extraction"]:
        raise ValueError("Модель Keras несовместима с энкодером или обработкой")
    if not np.isfinite(selection["threshold"]):
        raise ValueError("Некорректный порог модели Keras")
    tf = keras_module()
    with tf.device("/CPU:0"):
        model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
    if model.input_shape != (None, FEATURE_COUNT) or model.output_shape != (None, 1):
        raise ValueError("Некорректная форма модели Keras")
    return selection, identity, model


def analyze_file(path, root=DATA, *, device="auto"):
    device = extraction_device(device)
    audio = decode_media(path)
    selection, identity, model = load_bundle(root, device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    windows, result = windows_for(audio.samples)
    if windows:
        logits = iter(window_logits(model, FeatureEncoder(root, device)(windows)))
        for segment in result["segments"]:
            if segment["status"] == "ok":
                segment["raw_score"] = float(next(logits))
        result["raw_score"] = float(np.median([row["raw_score"] for row in result["segments"]
                                                if row["raw_score"] is not None]))
    raw = result["raw_score"]
    threshold = selection["threshold"]
    return {**result, "verdict": "inconclusive" if raw is None else
            ("suspected_fake" if raw >= threshold else "no_signs_found"),
            "analysis_type": "speech", "source_kind": audio.source_kind, "sample_rate": audio.sample_rate,
            "model": selection["model"], "model_sha256": selection["model_sha256"],
            "manifest_sha256": selection["manifest_sha256"], "encoder_sha256": identity["encoder_sha256"],
            "threshold": threshold, "score_type": "fake_logit", "encoder_device": device,
            "encoder_precision": identity["precision"]}

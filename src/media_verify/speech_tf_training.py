"""Cache frozen speech features, train the MLP and select a bilingual threshold."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .custom_data import stable_key
from .speech_benchmark import metrics, transform_audio
from .speech_models import digest_file, write_json
from .speech_tf import (BATCH_SIZE, FEATURE_COUNT, FeatureEncoder, encoder_sha, extraction_device,
                        extraction_identity, identity_hash, keras_module, save_array, window_logits, windows_for)
from .speech_tf_data import DATA, SEED, load_manifest, read_samples, rows

LANGUAGES = ("ru", "en")
TARGET_FPR = .05
LEGACY_CACHE_CODE_SHA256 = "faf9d51228bb01222e69e3ebcc8488904aa2fb7c9ddfbaf45ab56ebda08d6ec5"
PREVIOUS_CACHE_CODE_SHA256 = "70dc0edacb80880754189da3fedfd881c6450f0194ed565cbb3e6e98beca5b21"
PREVIOUS_AUGMENTATION_SHA256 = "e87d8c0a22bf7dc079cc84b6e60793a5b1f2c4f280ba86e1a0f4ef4fc6ac1968"
COMPATIBLE_AUGMENTATION_SHA256 = "c5d3b41227a541c92341a392e1b7273baa3213de50e325e84abca51bd72270b8"


def fit_threshold(scored, cohorts=None):
    """Search exact thresholds including ties. A refusal lowers recall, and FPR uses decisions."""
    values = np.asarray([row["raw_score"] for row in scored if row["raw_score"] is not None], dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Для выбора порога нужны конечные оценки валидации")
    thresholds = np.r_[np.unique(values), np.nextafter(values.max(), np.inf)]
    by_language = {language: [row for row in scored if row["source"]["language"] == language]
                   for language in LANGUAGES}

    def rates(subset, name):
        real = np.sort([row["raw_score"] for row in subset
                        if row["source"]["label"] == "real" and row["raw_score"] is not None])
        fake = [row for row in subset if row["source"]["label"] == "fake"]
        fake_scores = np.sort([row["raw_score"] for row in fake if row["raw_score"] is not None])
        if not len(real) or not len(fake):
            raise ValueError(f"Для порога {name} нужны настоящие записи с решением и синтетические записи")
        return ((len(real) - np.searchsorted(real, thresholds)) / len(real),
                (len(fake_scores) - np.searchsorted(fake_scores, thresholds)) / len(fake))

    fprs, recalls = zip(*(rates(subset, language) for language, subset in by_language.items()))
    groups = {}
    if cohorts is not None:
        for language, subset in by_language.items():
            for cohort in sorted(set(cohorts.values())):
                groups[f"{language}/{cohort}"] = [row for row in subset if cohorts[row["id"]] == cohort]
    constraints = [*fprs, *(rates(subset, name)[0] for name, subset in groups.items())]
    mean_fpr = np.mean(fprs, axis=0)
    mean_recall = np.mean(recalls, axis=0)
    admissible = np.flatnonzero(np.max(constraints, axis=0) <= TARGET_FPR)
    best = max(admissible, key=lambda i: (mean_recall[i], -mean_fpr[i], thresholds[i]))
    threshold = float(thresholds[best])
    result = {"threshold": threshold, "mean_fake_recall": float(mean_recall[best]),
              "mean_fpr": float(mean_fpr[best]),
              "by_language": {name: metrics(subset, threshold) for name, subset in by_language.items()}}
    if groups:
        result["by_language_cohort"] = {name: metrics(subset, threshold) for name, subset in groups.items()}
    return result


class FeatureCache:
    def __init__(self, root, manifest, device, sha=None):
        self.root = root
        self.manifest = manifest
        self.device = extraction_device(device)
        self.extraction = extraction_identity(encoder_sha(root) if sha is None else sha, self.device)
        self.manifest_sha = digest_file(manifest)
        self.identity = {"extraction": self.extraction, "manifest_sha256": self.manifest_sha,
                         "cache_code_sha256": digest_file(Path(__file__)),
                         "augmentation_code_sha256": {name: digest_file(Path(__file__).with_name(name))
                             for name in ("speech_benchmark.py", "custom_augmentation.py")}}
        self.directory = root / "features" / identity_hash(self.identity)
        augmentation = self.identity["augmentation_code_sha256"]
        if augmentation["custom_augmentation.py"] == COMPATIBLE_AUGMENTATION_SHA256:
            # The speech codecs, perturbations and feature extraction were unchanged.
            previous = {**augmentation, "custom_augmentation.py": PREVIOUS_AUGMENTATION_SHA256}
            candidates = [{**self.identity, "cache_code_sha256": revision, "augmentation_code_sha256": previous}
                          for revision in (PREVIOUS_CACHE_CODE_SHA256, LEGACY_CACHE_CODE_SHA256)]
            settings = root / "bundle/selection.json"
            saved_identity = (json.loads(settings.read_text(encoding="utf-8")).get("feature_cache_identity")
                              if settings.is_file() else None)
            for candidate in candidates:
                path = root / "features" / identity_hash(candidate)
                if saved_identity == candidate or (saved_identity is None and path.is_dir()):
                    self.identity, self.directory = candidate, path
                    break

    def path(self, row, variant="original"):
        key = identity_hash([row["id"], variant])
        return self.directory / key[:2] / f"{key}.npy"

    def load(self, row, variant="original"):
        value = np.load(self.path(row, variant), allow_pickle=False)
        if value.ndim != 2 or value.shape[1] != FEATURE_COUNT or value.dtype != np.float32:
            raise ValueError("Несовместимый кэш признаков XLS-R")
        return value

    def materialize(self, items):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        pending, windows, encoder = [], [], None

        def flush():
            nonlocal encoder
            if windows and encoder is None:
                encoder = FeatureEncoder(self.root, self.device)
            features = encoder(windows) if windows else np.empty((0, FEATURE_COUNT), dtype=np.float32)
            for path, start, end in pending:
                save_array(path, features[start:end])
            pending.clear()
            windows.clear()

        for count, row in enumerate(items, 1):
            variants = training_variants(row) if row["partition"] == "train" else ["original"]
            tasks = [(self.path(row, variant), variant) for variant in variants]
            missing = [(path, variant) for path, variant in tasks if not path.exists()]
            if missing:
                samples = read_samples(self.manifest, row)
                for path, variant in missing:
                    audio = samples if variant == "original" else transform_audio(samples, variant, row["id"])
                    current, _ = windows_for(audio)
                    start = len(windows)
                    windows.extend(current)
                    pending.append((path, start, len(windows)))
                if len(windows) >= BATCH_SIZE * 4 or len(pending) >= 100:
                    flush()
            if count % 250 == 0:
                print(f"XLS-R признаки: {count}/{len(items)}", flush=True)
        if pending:
            flush()
        return {"recordings": len(items), "feature_cache": str(self.directory), "extraction": self.extraction}


def training_variants(row):
    variants = ("telephone_8khz", "noise_20db", "opus")
    draw = stable_key(f"{SEED}/{row['id']}") % 9
    return ["original", variants[draw]] if draw < len(variants) else ["original"]


def _training_examples(cache, training):
    files = []
    for row in training:
        features = np.concatenate([cache.load(row, variant) for variant in training_variants(row)])
        if len(features):
            files.append((features, row["source"]["language"], row["source"]["label"]))
    counts = Counter((language, label) for _, language, label in files)
    if len(counts) != 4:
        raise ValueError("Для обучения нужны пригодные файлы обоих классов на RU и EN")
    features = np.concatenate([value for value, _, _ in files])
    labels = np.concatenate([np.full(len(value), label == "fake", dtype=np.float32) for value, _, label in files])
    weights = np.concatenate([np.full(len(value), len(features) / (4 * len(value) * counts[language, label]),
                               dtype=np.float32) for value, language, label in files])
    return features, labels[:, None], weights, {f"{language}/{label}": n for (language, label), n in counts.items()}


class ScoredFeatures:
    def __init__(self, cache, items):
        self.items = items
        arrays = [cache.load(row) for row in items]
        self.features = np.concatenate(arrays) if arrays else np.empty((0, FEATURE_COUNT), dtype=np.float32)
        self.limits = np.cumsum([0, *(len(array) for array in arrays)])

    def score(self, model):
        logits = window_logits(model, self.features)
        return [{**row, "raw_score": float(np.median(logits[start:end])) if end > start else None}
                for row, start, end in zip(self.items, self.limits, self.limits[1:])]


def _head(tf, features):
    keras = tf.keras
    layers = [keras.Input(shape=(FEATURE_COUNT,)), keras.layers.Normalization(
        mean=features.mean(axis=0).tolist(), variance=np.maximum(features.var(axis=0), 1e-6).tolist())]
    regularizer = keras.regularizers.L2(1e-4)
    layers.extend([keras.layers.Dense(128, activation="relu", kernel_regularizer=regularizer),
                   keras.layers.Dropout(.25), keras.layers.Dense(1, kernel_regularizer=regularizer)])
    model = keras.Sequential(layers, name="mlp")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-4),
                  loss=keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def selection_rank(result):
    return result["mean_fake_recall"], -result["mean_fpr"]


def _train_head(tf, features, labels, weights, validation, cohorts=None):
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = _head(tf, features)
    best, best_weights, history = None, None, []
    for epoch in range(1, 21):
        order = rng.permutation(len(features))
        model.reset_metrics()
        for start in range(0, len(order), 128):
            batch = order[start:start + 128]
            loss = model.train_on_batch(features[batch], labels[batch], sample_weight=weights[batch])
        result = {"epoch": epoch, "loss": float(loss), **fit_threshold(validation.score(model), cohorts)}
        history.append(result)
        if best is None or selection_rank(result) > selection_rank(best):
            best, best_weights = result, model.get_weights()
        print(f"Keras MLP, эпоха {epoch}: recall={result['mean_fake_recall']:.4f}, "
              f"FPR={result['mean_fpr']:.4f}", flush=True)
        if epoch - best["epoch"] == 5:
            break
    model.set_weights(best_weights)
    return model, best, history


def train(root=DATA, *, device="auto", separate_validation_cohorts=False):
    manifest = root / "manifest.json"
    data = load_manifest(manifest)
    cache = FeatureCache(root, manifest, device)
    bundle = root / "bundle"
    selection_path = bundle / "selection.json"
    validation_rows = rows(data, "validation")
    cohorts = ({row["id"]: "new" if row["id"].startswith("v2/") else "original" for row in validation_rows}
               if separate_validation_cohorts else None)
    if separate_validation_cohorts and set(cohorts.values()) != {"new", "original"}:
        raise ValueError("Для порога v2 нужны прежняя и новая валидация")
    calibration_sha = identity_hash(cohorts) if cohorts is not None else None
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if (selection["model"] != "mlp" or selection["manifest_sha256"] != cache.manifest_sha
                or selection["feature_cache_identity"] != cache.identity
                or selection.get("calibration_cohorts_sha256") != calibration_sha
                or digest_file(bundle / "mlp.keras") != selection["model_sha256"]):
            raise ValueError("Сохранённый эксперимент изменился. Укажите новую папку для обучения.")
        return selection
    if not cache.directory.is_dir():
        raise ValueError("Сначала подготовьте обучающие признаки командой prepare-speech-tf")
    features, labels, weights, counts = _training_examples(cache, rows(data, "train"))
    validation = ScoredFeatures(cache, validation_rows)
    tf = keras_module()
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()
    bundle.mkdir(parents=True, exist_ok=True)
    path = bundle / "mlp.keras"
    temp = bundle / "mlp.tmp.keras"
    with tf.device("/CPU:0"):
        model, best, history = _train_head(tf, features, labels, weights, validation, cohorts)
        model.save(temp, include_optimizer=False)
        restored = tf.keras.models.load_model(temp, compile=False, safe_mode=True)
        np.testing.assert_allclose(window_logits(restored, validation.features[:32]),
                                   window_logits(model, validation.features[:32]), atol=1e-6, rtol=1e-6)
        temp.replace(path)
    selected = {**best, "model_sha256": digest_file(path), "history": history}
    details = {"candidates": {"mlp": selected}, "eligible_train_files": counts, "train_windows": len(features),
               "tensorflow": tf.__version__, "keras": tf.keras.__version__, "seed": SEED}
    write_json(bundle / "validation.json", details)
    result = {"version": 1, "model": "mlp", "model_sha256": selected["model_sha256"],
              "manifest_sha256": cache.manifest_sha, "extraction": cache.extraction,
              "feature_cache_identity": cache.identity, "validation_sha256": digest_file(bundle / "validation.json"),
              "threshold": selected["threshold"], "target_fpr": TARGET_FPR,
              "detects_synthesis_at_target": selected["mean_fake_recall"] > 0}
    if calibration_sha:
        result["calibration_cohorts_sha256"] = calibration_sha
    write_json(selection_path, result)
    return result

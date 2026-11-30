"""Audited music preparation, model selection on validation and frozen evaluation."""

import csv
import hashlib
import math
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from filelock import FileLock

from . import music_tf as music

CODECS = (("libmp3lame", "128k", "mp3"), ("aac", "128k", "adts"), ("libopus", "96k", "ogg"))
HELD_OUT = {"HAIM:lyria-pro3", "Echoes:brev", "Echoes:elevenlabs"}
TARGET_FPR = .05


def pcm_hash(samples):
    if samples.dtype == np.dtype("<i2"):
        return hashlib.sha256(memoryview(samples).cast("B")).hexdigest()
    digest = hashlib.sha256()
    for start in range(0, len(samples), 1_048_576):
        block = samples[start:start + 1_048_576]
        if not np.isfinite(block).all():
            raise ValueError("Запись содержит неконечный PCM")
        digest.update(np.clip(np.rint(block * 32768), -32768, 32767).astype("<i2").tobytes())
    return digest.hexdigest()


def waveform(source, row):
    path = (source / row["path"]).resolve()
    if not path.is_relative_to(source.parent.resolve()):
        raise ValueError(f"Кэш вне каталога данных: {path}")
    samples = np.load(path, mmap_mode="r", allow_pickle=False)
    if samples.ndim != 1 or (samples.dtype.kind != "f" and samples.dtype != np.dtype("<i2")) or not len(samples):
        raise ValueError(f"Некорректный музыкальный PCM: {path}")
    return samples


def provenance(source):
    return {"manifest_sha256": music.file_hash(source / "manifest.csv"),
            "features_sha256": music.file_hash(music.__file__), "preprocessing": music.FEATURE_SPEC,
            "training_code_sha256": music.file_hash(__file__)}


def audit_rows(source):
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    split_priority = {"test": 0, "validation": 1, "train": 2}
    groups, ids = defaultdict(set), defaultdict(set)
    for row in rows:
        if row["split"] not in split_priority or row["label"] not in {"real", "fake"} or row["domain"] != "music":
            raise ValueError("Некорректная строка музыкального манифеста")
        if row["source"] in HELD_OUT and row["split"] != "test":
            raise ValueError(f"Отложенный генератор вне теста: {row['source']}")
        if row.get("group"):
            groups[row["group"]].add(row["split"])
        for key in ("sha256", "track_id", "original_id"):
            if row.get(key):
                identity = row[key] if key == "sha256" else f"{row['source']}:{row[key]}"
                ids[(key, identity)].add(row["split"])
    if any(len(splits) > 1 for splits in (*groups.values(), *ids.values())):
        raise ValueError("Известный ID, хеш или группа присутствует в нескольких выборках")

    duplicates = defaultdict(list)
    for index, row in enumerate(rows, 1):
        samples = waveform(source, row)
        row.update(pcm16_sha256=pcm_hash(samples), duration_seconds=len(samples) / music.RATE)
        duplicates[row["pcm16_sha256"]].append(row)
        if index % 500 == 0:
            print(f"Музыка: проверен PCM {index}/{len(rows)}", file=sys.stderr, flush=True)
    selected, excluded = [], []
    for same in duplicates.values():
        if len({r["label"] for r in same}) > 1:
            excluded.extend({**r, "reason": "conflicting_pcm_label"} for r in same)
            continue
        same.sort(key=lambda r: split_priority[r["split"]])
        selected.append(same[0])
        excluded.extend({**r, "reason": "duplicate_pcm"} for r in same[1:])
    return selected, excluded


def reencode(samples, variant):
    encoder, bitrate, container = CODECS[variant]
    common = ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-threads", "1"]
    pcm = ["-f", "f32le", "-ac", "1", "-ar", str(music.RATE)]
    encoded_rate = ["-ar", "48000"] if container == "ogg" else []
    try:
        encoded = subprocess.run([*common, *pcm, "-i", "pipe:0", *encoded_rate,
                                  "-c:a", encoder, "-b:a", bitrate, "-f", container, "pipe:1"],
                                 input=music.normalized(samples).astype("<f4", copy=False).tobytes(), capture_output=True, timeout=180, check=True)
        decoded = subprocess.run([*common, "-i", "pipe:0", *pcm, "pipe:1"], input=encoded.stdout,
                                 capture_output=True, timeout=180, check=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Ошибка перекодирования {encoder}: {exc.stderr.decode('utf-8', 'replace')[-400:]}") from exc
    wave = np.frombuffer(decoded.stdout, dtype="<f4")[:len(samples)]
    if not len(wave):
        raise ValueError(f"Пустой звук после {encoder}")
    return np.pad(wave, (0, len(samples) - len(wave)))


def fixed_key(row):
    return hashlib.sha256(f"{music.SEED}/{row['pcm16_sha256']}".encode()).digest()


def write_features(path, cube):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, cube, allow_pickle=False)
    tmp.replace(path)


def prepare(root=music.ROOT, source=music.SOURCE):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "experiment.lock", timeout=0):
        identity = provenance(source)
        protocol = root / "prepared.json"
        if protocol.exists():
            old = music.read_json(protocol)
            if old["identity"] != identity:
                raise ValueError("Протокол изменился. Укажите новый --root")
            if all((root / r["features"]).is_file() for r in old["recordings"] if "features" in r):
                return old["audit"]
        rows, excluded = audit_rows(source)
        train = defaultdict(list)
        for row in rows:
            if row["split"] == "train":
                if row["duration_seconds"] < 12:
                    excluded.append({**row, "reason": "short_train"})
                else:
                    train[row["label"]].append(row)
        if not all(train.get(label) for label in ("real", "fake")):
            raise ValueError("Для обучения нужны обе категории музыки")
        quota = min(map(len, train.values()))
        namespace = hashlib.sha256(repr(identity).encode()).hexdigest()[:20]
        cache = f"features/{namespace}"
        selected = []
        for label in ("real", "fake"):
            order = sorted(train[label], key=fixed_key)
            for index, row in enumerate(order[:quota]):
                selected.append({**row, "codec": index % 3, "features": f"{cache}/{row['pcm16_sha256']}.npy"})
            excluded.extend({**r, "reason": "class_balance"} for r in order[quota:])
        selected.extend({**r, "features": f"{cache}/{r['pcm16_sha256']}.npy"} if r["split"] == "validation" else r
                        for r in rows if r["split"] != "train")

        def feature_file(row):
            path = root / row["features"]
            if path.is_file():
                return len(np.load(path, mmap_mode="r", allow_pickle=False))
            samples = waveform(source, row)
            if row["split"] == "train":
                start = int.from_bytes(fixed_key(row)[:8], "big") % (len(samples) - music.WINDOW + 1)
                window = samples[start:start + music.WINDOW]
                clean = music.spectral_features(window)
                augmented = music.spectral_features(reencode(window, row["codec"])) if clean is not None else None
                features = [clean, augmented] if clean is not None and augmented is not None else []
            else:
                features = [cube for _, cube in music.extract_track(samples) if cube is not None]
            cube = np.asarray(features, dtype=np.float16).reshape((-1, *music.SHAPE))
            write_features(path, cube)
            return len(cube)

        work = [row for row in selected if "features" in row]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for index, (row, count) in enumerate(zip(work, pool.map(feature_file, work), strict=True), 1):
                row["windows"] = count
                if index % 200 == 0:
                    print(f"Музыка: подготовлены признаки {index}/{len(work)}", file=sys.stderr, flush=True)
        # Retain the same codec counts in both classes if a random crop was silent.
        balanced = []
        for codec in range(3):
            buckets = [[r for r in selected if r["split"] == "train" and r["label"] == label
                        and r["codec"] == codec and r["windows"] == 2] for label in ("real", "fake")]
            for bucket in buckets:
                balanced.extend(bucket[:min(map(len, buckets))])
        kept = {r["pcm16_sha256"] for r in balanced}
        excluded.extend({**r, "reason": "silent_crop" if not r["windows"] else "balance_after_silence"}
                        for r in selected if r["split"] == "train" and r["pcm16_sha256"] not in kept)
        selected = balanced + [r for r in selected if r["split"] != "train"]
        audit = {"source_files": len(rows) + sum(r["reason"] in {"duplicate_pcm", "conflicting_pcm_label"} for r in excluded),
                 "counts": dict(Counter(f"{r['split']}/{r['label']}" for r in selected)),
                 "excluded": dict(Counter(r["reason"] for r in excluded))}
        music.write_json(protocol, {"identity": identity, "audit": audit, "recordings": selected, "excluded": excluded})
        return audit


def metrics(rows, threshold):
    counts = Counter((row["label"], music.verdict(row["raw_score"], threshold)) for row in rows)
    tp, fp = (counts[label, "suspected_fake"] for label in ("fake", "real"))
    tn = counts["real", "no_signs_found"]
    fake = sum(n for (label, _), n in counts.items() if label == "fake")
    refusals = sum(n for (_, decision), n in counts.items() if decision == "inconclusive")
    total = len(rows)
    return {"count": total, "tp": tp, "fp": fp, "tn": tn, "refusals": refusals,
            "accuracy": (tp + tn) / total if total else None, "fpr": fp / (fp + tn) if fp + tn else None,
            "recall": tp / fake if fake else None, "coverage": 1 - refusals / total if total else None}


def fit_threshold(rows):
    real = sorted(r["raw_score"] for r in rows if r["label"] == "real" and r["raw_score"] is not None)
    fake = sorted(r["raw_score"] for r in rows if r["label"] == "fake" and r["raw_score"] is not None)
    if not real or not any(r["label"] == "fake" for r in rows):
        raise ValueError("Для порога нужна валидация с двумя классами и оценками настоящей музыки")
    budget = math.floor(TARGET_FPR * len(real))
    boundary = float(np.nextafter(real[len(real) - budget - 1], np.inf))
    candidates = [v for v in sorted(set(real + fake)) if v >= boundary]
    ceiling = float(np.nextafter(max(real + fake), np.inf))
    threshold, report = max(((t, metrics(rows, t)) for t in (boundary, *candidates, ceiling)),
                            key=lambda item: (item[1]["recall"], -item[1]["fpr"], item[0]))
    return {"threshold": threshold, **report}


def build_model(tf, name, features):
    layers = tf.keras.layers
    shape = (512,) if name == "logistic" else music.SHAPE
    inputs = layers.Input(shape)
    if name == "logistic":
        x = layers.Normalization(mean=features.mean(0), variance=np.maximum(features.var(0), 1e-6))(inputs)
    else:
        x = inputs
        for width in (16, 32, 64):
            x = layers.SeparableConv2D(width, 5 if width == 16 else 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
        x = layers.Dropout(.25)(layers.Dense(32, activation="relu")(x))
    model = tf.keras.Model(inputs, layers.Dense(1, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x))
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def train_candidate(tf, target, name, cubes, labels, weights, val, val_cube, slices, batch):
    tf.keras.utils.set_random_seed(music.SEED)
    rng = np.random.default_rng(music.SEED)
    features = music.model_inputs(cubes, name)
    model = build_model(tf, name, features)
    best, best_weights, history = None, None, []
    for epoch in range(1, 21):
        order = rng.permutation(len(features))
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            model.train_on_batch(features[idx], labels[idx], sample_weight=weights[idx])
        scores = music.predict(tf, target, model, val_cube, name, batch)
        score_rows = [{**row, "raw_score": float(np.median(scores[a:b])) if b > a else None}
                      for row, (a, b) in zip(val, slices, strict=True)]
        current = {"epoch": epoch, **fit_threshold(score_rows)}
        history.append(current)
        print(f"{name} эпоха {epoch}: recall={current['recall']:.3f}, FPR={current['fpr']:.3f}", file=sys.stderr, flush=True)
        if best is None or (current["recall"], -current["fpr"]) > (best["recall"], -best["fpr"]):
            best, best_weights = current, model.get_weights()
        if epoch - best["epoch"] >= 4:
            break
    model.set_weights(best_weights)
    return model, {**best, "history": history, "batch": batch, "variable_device": model.weights[0].handle.device}


def train(root=music.ROOT, source=music.SOURCE, device="cuda"):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "experiment.lock", timeout=0):
        protocol = root / "prepared.json"
        data = music.read_json(protocol)
        if data["identity"] != provenance(source):
            raise ValueError("Подготовленный музыкальный протокол не совпадает с исходниками")
        if (root / "bundle/selection.json").is_file():
            selection, _ = music.verify_bundle(root)
            if selection["prepared_sha256"] != music.file_hash(protocol):
                raise ValueError("Готовая модель относится к другой подготовленной выборке")
            return selection
        gpu_probe = music.probe_gpu() if device == "cuda" else None
        tf, target, used, device_name = music.tensorflow(device)
        rows = data["recordings"]
        training = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "validation"]
        def load(row):
            return np.load(root / row["features"], allow_pickle=False)
        cubes = np.concatenate([load(row) for row in training])
        labels = np.repeat([r["label"] == "fake" for r in training], 2).astype(np.float32).reshape(-1, 1)
        counts = Counter((r["label"], r["source"]) for r in training)
        sources = Counter(label for label, _ in counts)
        weights = np.repeat([1 / (sources[r["label"]] * counts[r["label"], r["source"]]) for r in training], 2)
        weights = (weights / weights.mean()).astype(np.float32)
        validation_cubes = [load(row) for row in val]
        limits = np.cumsum([0, *(len(x) for x in validation_cubes)])
        slices = list(zip(limits[:-1], limits[1:], strict=True))
        val_cube = np.concatenate(validation_cubes)
        reports, models = {}, {}
        for name in ("logistic", "cnn"):
            for batch in (32, 16, 8):
                try:
                    with tf.device(target):
                        model, report = train_candidate(tf, target, name, cubes, labels, weights, val, val_cube, slices, batch)
                    break
                except tf.errors.ResourceExhaustedError:
                    if batch == 8:
                        raise
                    tf.keras.backend.clear_session()
            if used == "cuda" and "GPU:0" not in report["variable_device"]:
                raise music.MusicDeviceError("Обучаемые веса размещены вне GPU")
            reports[name], models[name] = report, model
        winner = max(reports, key=lambda name: (reports[name]["recall"], -reports[name]["fpr"], name == "logistic"))
        bundle = root / "bundle"
        bundle.mkdir(exist_ok=True)
        temporary = bundle / "model.tmp.keras"
        models[winner].save(temporary)
        temporary.replace(bundle / "model.keras")
        result = {"version": 1, "model": winner, "model_sha256": music.file_hash(bundle / "model.keras"),
                  "prepared_sha256": music.file_hash(protocol), **data["identity"], "seed": music.SEED,
                  "threshold": reports[winner]["threshold"], "target_fpr": TARGET_FPR,
                  "operational": reports[winner]["recall"] > 0, "device": used, "device_name": device_name,
                  "gpu_probe": gpu_probe, "candidates": reports}
        music.write_json(bundle / "selection.json", result)
        return result

"""Score a frozen music bundle on local and external tests."""

import csv
import sys
from collections import defaultdict, deque

import numpy as np
from filelock import FileLock

from . import music_tf as music
from .music_tf_training import CODECS, fixed_key, metrics, pcm_hash, provenance, reencode, waveform


def stable_sample(rows, limit):
    pools = defaultdict(deque)
    for row in sorted(rows, key=fixed_key):
        pools[row["source"]].append(row)
    result = []
    while pools and len(result) < limit:
        for source in sorted(pools):
            result.append(pools[source].popleft())
            if not pools[source]:
                del pools[source]
            if len(result) == limit:
                break
    return result


def score(tf, target, selection, model, candidates, read, codec=None):
    rows, windows, pending = [], [], []

    def flush():
        scores = music.predict(tf, target, model, windows, selection["model"])
        start = 0
        for row, count in pending:
            end = start + count
            rows.append({**row, "windows": count, "raw_score": float(np.median(scores[start:end])) if count else None})
            start = end
        windows.clear()
        pending.clear()

    for index, row in enumerate(candidates, 1):
        samples = read(row)
        if pcm_hash(samples) != row["pcm16_sha256"]:
            raise ValueError(f"Изменился PCM {row['path']}")
        if codec is not None:
            samples = reencode(samples, codec)
        features = [cube for _, cube in music.extract_track(samples) if cube is not None]
        windows.extend(features)
        pending.append((row, len(features)))
        if len(windows) >= 128 or len(pending) >= 32:
            flush()
        if index % 100 == 0:
            print(f"Музыкальный тест: {index}/{len(candidates)}", file=sys.stderr, flush=True)
    if pending:
        flush()
    return rows


def division(seconds):
    return "<30" if seconds < 30 else ("30–120" if seconds < 120 else "≥120")


def summarize(rows, threshold, operational=True):
    if not operational:
        rows = [{**row, "raw_score": None} for row in rows]
    groups = {"source": defaultdict(list), "duration": defaultdict(list), "genre": defaultdict(list),
              "generator": defaultdict(list)}
    for row in rows:
        groups["source"][row["source"]].append(row)
        groups["duration"][division(row["duration_seconds"])].append(row)
        groups["genre"][row.get("genre") or "unknown"].append(row)
        if row["label"] == "fake":
            groups["generator"][row.get("generator") or row["source"].split(":", 1)[-1]].append(row)
    return {"overall": metrics(rows, threshold),
            **{f"by_{name}": {key: metrics(items, threshold) for key, items in sorted(group.items())}
               for name, group in groups.items()}}


def summary_md(output, report):
    def pct(value):
        return "—" if value is None else f"{value:.2%}"

    lines = ["# Проверка TensorFlow на музыке", "",
             f"Модель `{report['model']}`, порог `{report['threshold']}`, устройство `{report['device_name']}`.", "",
             "| Набор | Файлы | Accuracy | FPR | Полнота | Покрытие |",
             "|---|---:|---:|---:|---:|---:|"]
    def append_row(key, entry):
        lines.append(f"| {key} | {entry['count']} | " + " | ".join(pct(entry[k]) for k in ("accuracy", "fpr", "recall", "coverage")) + " |")

    append_row("Основная выборка", report["primary"]["overall"])
    for name, entry in report["stress"].items():
        append_row(f"Парный тест · {name}", entry["overall"])
    lines += ["", f"Ориентир 85% accuracy на этом тесте {'достигнут' if report['accuracy_85_met'] else 'не достигнут'}.", "",
              "FPR считается среди настоящих треков с решением. Отказы входят в знаменатели accuracy и полноты."]
    if not report["operational"]:
        lines += ["", "Рабочий порог не найден на валидации."]
    for key, title in (("by_source", "Источники"), ("by_generator", "Генераторы"), ("by_duration", "Длительность, с")):
        lines += ["", f"## {title}", "", "| Группа | Файлы | Accuracy | FPR | Полнота | Покрытие |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, entry in report["primary"][key].items():
            append_row(name, entry)
    if report["stress"]:
        lines += ["", "## Изменения после перекодирования", "",
                  "| Кодек | Изменилось решений | Медиана абсолютного изменения балла |",
                  "|---|---:|---:|"]
        for name, entry in report["stress"].items():
            if name != "original":
                delta = entry["median_absolute_score_delta"]
                lines.append(f"| {name} | {entry['verdict_changes']}/{entry['overall']['count']} | {f'{delta:.3f}' if delta is not None else '—'} |")
    lines += ["", "[Пофайловые оценки](benchmark.json)", ""]
    temporary = output / "summary.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output / "summary.md")


def evaluate(root, source, output, device="cuda", stress=24, downloads=None, fma=None):
    if stress < 0:
        raise ValueError("Размер стресс-теста должен быть неотрицательным")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "evaluation.lock", timeout=0):
        protocol = root / "prepared.json"
        data = music.read_json(protocol)
        tf, target, actual, device_name = music.tensorflow(device)
        selection, model = music.load_bundle(root, tf, target)
        if music.file_hash(protocol) != selection["prepared_sha256"] or data["identity"] != provenance(source):
            raise ValueError("Тестовый протокол или исходный манифест отличаются от зафиксированных при обучении")
        if actual == "cuda" and "GPU:0" not in model.weights[0].handle.device:
            raise music.MusicDeviceError("Оценка музыкальной модели не размещена на GPU")
        threshold = selection["threshold"]
        operational = selection["operational"]
        external_audit = None
        if downloads is None:
            candidates = [row for row in data["recordings"] if row["split"] == "test"]
            genres = source / "group-genres.csv"
            if genres.is_file():
                with genres.open(encoding="utf-8-sig", newline="") as stream:
                    by_group = {row["group"]: row["genre"] for row in csv.DictReader(stream)}
                candidates = [{**row, "genre": by_group.get(row["group"])} for row in candidates]
            def read(row):
                return waveform(source, row)
        else:
            from .music_tf_external import prepare_external

            output = output / "external"
            candidates, read, external_audit = prepare_external(downloads, fma, output, data)

        rows = score(tf, target, selection, model, candidates, read)
        primary = summarize(rows, threshold, operational)
        stress_report = {}
        variants = {}
        if stress:
            chosen = [row for label in ("real", "fake") for row in stable_sample([r for r in candidates if r["label"] == label], stress)]
            keys = {r["pcm16_sha256"] for r in chosen}
            variants["original"] = [r for r in rows if r["pcm16_sha256"] in keys]
            original = {r["pcm16_sha256"]: r["raw_score"] for r in variants["original"]}
            def decision(value):
                return music.verdict(value, threshold, operational)
            for index, name in enumerate(("mp3", "aac", "opus")):
                variants[name] = score(tf, target, selection, model, chosen, read, index)
            for name, scored in variants.items():
                pairs = [(original[r["pcm16_sha256"]], r["raw_score"]) for r in scored]
                deltas = [abs(a - b) for a, b in pairs if a is not None and b is not None]
                stress_report[name] = {**summarize(scored, threshold, operational),
                                       "codec": list(CODECS[("mp3", "aac", "opus").index(name)]) if name != "original" else None,
                                       "verdict_changes": sum(decision(a) != decision(b) for a, b in pairs),
                                       "median_absolute_score_delta": float(np.median(deltas)) if deltas else None}
        report = {"model": selection["model"], "model_sha256": selection["model_sha256"], "threshold": threshold,
                  "prepared_sha256": selection["prepared_sha256"], "device": actual, "device_name": device_name,
                  "operational": selection["operational"], "external_audit": external_audit,
                  "accuracy_85_met": primary["overall"]["accuracy"] >= .85, "primary": primary, "stress": stress_report}
        music.write_json(output / "benchmark.json", {**report, "predictions": rows, "stress_predictions": variants})
        summary_md(output, report)
        return {"primary": primary["overall"], "accuracy_85_met": report["accuracy_85_met"], "device_name": device_name,
                "stress": {name: data["overall"] for name, data in stress_report.items()}}

"""Evaluate the frozen speech MLP on held-out recordings."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from .config import SPEECH_TF_REPORTS
from .custom_data import stable_key
from .speech_benchmark import metrics
from .speech_external_data import duration_group
from .speech_models import digest_file, write_json
from .speech_tf import identity_hash, load_bundle
from .speech_tf_data import DATA, load_manifest, rows
from .speech_tf_training import FeatureCache, ScoredFeatures

DIAGNOSTIC_PER_SOURCE = 100


def diagnostic_sample(items):
    pools = defaultdict(lambda: defaultdict(list))
    for row in items:
        pools[row["source"]["id"]][duration_group(row["duration_seconds"])].append(row)
    selected = []
    for _, buckets in sorted(pools.items()):
        ordered = [sorted(bucket, key=lambda row: stable_key(f"42/{row['id']}"))
                   for _, bucket in sorted(buckets.items())]
        interleaved = [bucket[i] for i in range(max(map(len, ordered))) for bucket in ordered if i < len(bucket)]
        selected.extend(interleaved[:DIAGNOSTIC_PER_SOURCE])
    return selected


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _measured(items, threshold):
    result = metrics(items, threshold)
    if len({row["source"]["label"] for row in items}) < 2:
        result.update(accuracy=None, accuracy_ci95_wilson=None)
    return result


def _grouped(scored, threshold, key):
    groups = defaultdict(list)
    for row in scored:
        name = key(row)
        if name is not None:
            groups[name].append(row)
    return {name: _measured(group, threshold) for name, group in sorted(groups.items())}


def summarize_scores(scored, threshold):
    return {partition: {"overall": _measured(items, threshold),
        "by_language": _grouped(items, threshold, lambda row: row["source"]["language"]),
        "by_source": _grouped(items, threshold, lambda row: row["source"]["name"]),
        "by_corpus": _grouped(items, threshold, lambda row: row["source"]["corpus"]),
        "by_generator": _grouped(items, threshold, lambda row: row["source"]["generator"]),
        "by_language_duration": _grouped(items, threshold,
            lambda row: f"{row['source']['language']}/{duration_group(row['duration_seconds'])}")}
        for partition in ("test", "external", "diagnostic")
        if (items := [row for row in scored if row["partition"] == partition])}


def _predictions(output, name, scored, threshold):
    path = output / f"{name}-predictions.csv"
    temp = path.with_suffix(".tmp")
    keys = ("id", "partition", "source", "language", "label", "generator", "duration_seconds", "raw_score", "verdict")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in scored:
            raw, source = row["raw_score"], row["source"]
            verdict = "inconclusive" if raw is None else ("suspected_fake" if raw >= threshold else "no_signs_found")
            writer.writerow({**{k: row[k] for k in ("id", "partition", "duration_seconds", "raw_score")},
                **{k: source[k] for k in ("language", "label", "generator")}, "source": source["name"], "verdict": verdict})
    temp.replace(path)


def _write_summary(output, report):
    def pct(value):
        return "—" if value is None else f"{value:.2%}"

    def line(name, cohort, values):
        return (f"| {name} | {cohort} | {values['count']} | {pct(values.get('accuracy'))} | "
                f"{pct(values.get('fpr'))} | {pct(values.get('fake_recall'))} | {pct(values['coverage'])} |")

    table = ["| Модель | Выборка | Файлов | Accuracy | FPR | Полнота синтеза | Покрытие |",
             "|---|---|---:|---:|---:|---:|---:|"]
    winner = report["selected_model"]
    text = ["# Классификатор ИИ-речи на TensorFlow", "",
            f"Модель `{winner}`. Порог зафиксирован по валидации при FPR до 5% в каждом языке.",
            "FPR рассчитан среди принятых решений. Отказы остаются в знаменателях полноты и accuracy.",
            "", "## Валидация", "", *table]
    for name, result in report["validation"]["candidates"].items():
        text.extend(line(name, lang, result["by_language"][lang]) for lang in ("ru", "en"))
    text.extend(["", "## Основной тест и внешняя настоящая речь", "", *table])
    for name, result in report["models"].items():
        test = result["evaluation"]["test"]
        text.append(line(name, "RU/EN", test["overall"]))
        text.extend(line(name, lang, group) for lang, group in test["by_language"].items())
        external = result["evaluation"].get("external", {}).get("by_source", {})
        text.extend(line(name, source, group) for source, group in external.items())
    text.extend(["", f"Ориентир 85% accuracy на основном тесте: {'достигнут' if report['accuracy_85_met'] else 'не достигнут'}.",
        f"Ненулевая полнота синтеза при ограничении FPR на валидации: {'да' if report['selection_detects_synthesis'] else 'нет'}.",
        "", "Группы по генератору, источнику и длительности, отдельная диагностика архивов и данные об исключениях приведены в `benchmark.json`.",
        "Файлы теста ранее оценивались в проекте. При обучении и выборе порога новой модели эти оценки не использовались.",
        "Зависимость данных от авторского предобучения и совпадения неизвестных дикторов проверить полностью нельзя.", ""])
    target = output / "summary.md"
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(text), encoding="utf-8")
    temp.replace(target)


def evaluate(root=DATA, *, output=SPEECH_TF_REPORTS, device="auto"):
    manifest = root / "manifest.json"
    data = load_manifest(manifest)
    cache = FeatureCache(root, manifest, device)
    device = cache.device
    torch.set_num_threads(min(4, torch.get_num_threads()))
    selection, extraction, model = load_bundle(root, device, manifest=manifest)
    if selection["model"] != "mlp":
        raise ValueError("Для отложенной оценки требуется сохранённый MLP")
    if selection["extraction"] != extraction:
        raise ValueError("Для оценки используйте тип устройства, на котором подготовлены обучающие признаки")
    selection_path = root / "bundle/selection.json"
    validation_path = root / "bundle/validation.json"
    if digest_file(validation_path) != selection["validation_sha256"]:
        raise ValueError("Отчёт обучающей валидации изменился")
    output.mkdir(parents=True, exist_ok=True)
    selected_sha = digest_file(selection_path)
    training_validation = _read_json(validation_path)
    chosen = training_validation["candidates"][selection["model"]]
    if chosen["threshold"] != selection["threshold"] or chosen["model_sha256"] != selection["model_sha256"]:
        raise ValueError("Порог или веса не соответствуют результату обучающей валидации")
    items = rows(data, "test", "external") + diagnostic_sample(rows(data, "diagnostic"))
    freeze_path = output / "evaluation.freeze.json"
    frozen = {"selected_bundle_sha256": selected_sha, "threshold": selection["threshold"],
              "recording_ids_sha256": identity_hash([row["id"] for row in items])}
    if freeze_path.is_file() and _read_json(freeze_path) != frozen:
        raise ValueError("Порог или состав теста изменились после фиксации оценки")
    if not freeze_path.exists():
        write_json(freeze_path, frozen)
    cache.materialize(items)
    scored = []
    for start in range(0, len(items), 128):
        scored.extend(ScoredFeatures(cache, items[start:start + 128]).score(model))
    winner = selection["model"]
    threshold = selection["threshold"]
    measured = summarize_scores(scored, threshold)
    report = {"version": 2, "selected_model": winner, "selected_bundle_sha256": selected_sha,
              "manifest_sha256": cache.manifest_sha, "model_sha256": selection["model_sha256"],
              "target_validation_fpr": selection["target_fpr"],
              "selection_detects_synthesis": selection["detects_synthesis_at_target"], "audit": data["audit"],
              "diagnostic_sample_max_per_source": DIAGNOSTIC_PER_SOURCE, "diagnostic_seed": 42,
              "validation": {**training_validation, "candidates": {winner: chosen}}, "test_used_for_selection": False,
              "accuracy_85_met": measured["test"]["overall"]["accuracy"] >= .85,
              "models": {winner: {"threshold": threshold, "evaluation": measured}}}
    if (digest_file(selection_path) != selected_sha or digest_file(validation_path) != selection["validation_sha256"]
            or _read_json(freeze_path) != frozen):
        raise ValueError("Выбор модели изменился во время оценки")
    _predictions(output, winner, scored, threshold)
    write_json(output / "benchmark.json", report)
    _write_summary(output, report)
    return {"selected_model": winner, "accuracy_85_met": report["accuracy_85_met"],
            "test": report["models"][winner]["evaluation"]["test"]["overall"],
            "benchmark": str(output / "benchmark.json"), "summary": str(output / "summary.md")}

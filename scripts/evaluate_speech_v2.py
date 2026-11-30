"""Compare the frozen v2 head with v1 on the exact historical speech benchmarks."""

import csv
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.speech_benchmark import metrics
from media_verify.speech_external_data import duration_group
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import FeatureEncoder, identity_hash, load_bundle, window_logits
from media_verify.speech_tf_data import load_manifest, rows
from media_verify.speech_tf_evaluation import diagnostic_sample
from media_verify.speech_tf_training import FeatureCache, ScoredFeatures
from scripts import evaluate_partial_speech as synthetic_partial
from scripts import evaluate_public_partial_speech as public_partial
from scripts import evaluate_pyara as pyara
from scripts import evaluate_speech_benchmarks as packed
from scripts import evaluate_speech_codecs as codecs
from scripts.speech_v2_data import PACKED, PARTIAL, freeze_benchmarks, read_json

METRICS = ("accuracy", "fake_recall", "fpr", "coverage")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(records, key):
    result = {key(row): row for row in records}
    require(len(records) == len(result), "Повтор записи в контрольной выборке")
    return result


def same_rows(left, right, key):
    left_keys, right_keys = keyed(left, key), keyed(right, key)
    require(left_keys.keys() == right_keys.keys(), "Изменились ID контрольных записей")
    return [(row, right_keys[key(row)]) for row in left]


def match_field(first, second, field):
    require((first.get(field) or "") == (second.get(field) or ""),
            f"Изменилось поле {field} для {first.get('id')}")


def score_value(row):
    raw = row["raw_score"]
    return float(raw) if raw not in (None, "") else None


def paired_rows(expected, old, new, *, key=lambda row: row["id"], verify=()):
    keyed_v2 = keyed(new, key)
    same_rows(expected, new, key)
    result = []
    for row, previous in same_rows(expected, old, key):
        current = keyed_v2[key(row)]
        for field in verify:
            match_field(row, previous, field)
        for field in ("pcm16_sha256", "pcm_float_sha256"):
            if field in current:
                match_field(row, current, field)
        result.append({**row, "v1": score_value(previous), "v2": score_value(current)})
    return result


def measures(items, thresholds):
    by_version = {}
    for name, threshold in thresholds.items():
        scored = [{"source": {"label": row["label"]}, "raw_score": row[name]} for row in items]
        by_version[name] = metrics(scored, threshold)
    changes = {k: (by_version["v2"][k] - by_version["v1"][k]) * 100
               if all(group.get(k) is not None for group in by_version.values()) else None for k in METRICS}
    return {**by_version, "delta_pp": changes}


def summaries(items, thresholds):
    groups = defaultdict(list)
    for row in items:
        for name in ("language", "corpus", "generator"):
            if row.get(name):
                groups[f"{name}/{row[name]}"].append(row)
        groups[f"duration/{duration_group(row.get('duration_seconds'))}"].append(row)
    return {"overall": measures(items, thresholds),
            "groups": {name: measures(group, thresholds) for name, group in sorted(groups.items())}}


@dataclass
class Evaluation:
    baseline: Path
    root: Path
    reports: Path
    output: Path
    downloads: Path
    cache: FeatureCache
    selection: dict
    extraction: dict
    model: object
    encoder: FeatureEncoder

    def v1_identity(self):
        selection = read_json(self.baseline / "bundle/selection.json")
        path = self.baseline / "bundle" / f"{selection['model']}.keras"
        require(digest_file(path) == selection["model_sha256"], "Изменились веса v1")
        return {"selection": digest_file(self.baseline / "bundle/selection.json"),
                "training": digest_file(self.baseline / "manifest.json"), "weights": selection["model_sha256"],
                "threshold": selection["threshold"]}

    def verify_report(self, report, sample=None):
        frozen = self.v1_identity()
        wrapped = report.get("identity", report)
        artifact_map = (wrapped.get("artifacts_sha256") or report.get("model_artifacts_sha256")
                        or report.get("artifacts") or {})
        require(all(value in artifact_map.values() for key, value in frozen.items() if key != "threshold")
                if artifact_map else
                (wrapped.get("selection_sha256") or report.get("selected_bundle_sha256")) == frozen["selection"]
                and (wrapped.get("weights_sha256") or report.get("model_sha256")) == frozen["weights"]
                and (wrapped.get("training_sha256") or report.get("manifest_sha256") or frozen["training"])
                == frozen["training"], "Отчёт не соответствует комплекту v1")
        threshold = report["models"][report["selected_model"]]["threshold"] if "models" in report else report["threshold"]
        require(threshold == frozen["threshold"], "В отчёте указан другой порог v1")
        runner = wrapped.get("runner_sha256") or wrapped.get("scorer_sha256")
        if runner:
            require(runner == digest_file(Path(packed.__file__)), "Изменился протокол оценки речевого набора")
        if "extraction" in report:
            identity = {key: value for key, value in report["extraction"].items() if key != "device"}
            require(identity == self.extraction, "Различается протокол извлечения признаков v1 и v2")
        if sample is not None:
            require(digest_file(sample) == wrapped.get("sample_sha256"), f"Изменилась выборка {sample}")

    def identity(self, sample):
        return {"sample_sha256": digest_file(sample), "weights_sha256": self.selection["model_sha256"],
                "selection_sha256": digest_file(self.root / "bundle/selection.json"), "extraction": self.extraction,
                "runner_sha256": digest_file(Path(__file__))}

    def main(self, prepare_features):
        directory = self.reports / "speech-tf"
        self.verify_report(read_json(directory / "benchmark.json"))
        selections = []
        for root in (self.baseline, self.root):
            data = load_manifest(root / "manifest.json")
            selections.append(rows(data, "test", "external") + diagnostic_sample(rows(data, "diagnostic")))
        originals, items = selections
        frozen = read_json(directory / "evaluation.freeze.json")
        require(frozen["selected_bundle_sha256"] == self.v1_identity()["selection"]
                and frozen["recording_ids_sha256"] == identity_hash([row["id"] for row in originals]),
                "Основной тест не совпадает с зафиксированной выборкой")
        for old, new in same_rows(originals, items, lambda row: row["id"]):
            for field in ("pcm_sha256", "npy_sha256", "source_id", "partition"):
                match_field(old, new, field)
        prepare_features()
        self.cache.materialize(items)
        scored = []
        for start in range(0, len(items), 64):
            scored.extend(ScoredFeatures(self.cache, items[start:start + 64]).score(self.model))
        expected = [{**{key: row[key] for key in ("id", "partition", "pcm_sha256", "duration_seconds")},
                     **{key: row["source"][key] for key in ("label", "language", "generator", "corpus")}}
                    for row in items]
        comparisons = paired_rows(expected, csv_rows(directory / "mlp-predictions.csv"), scored,
                                  verify=("label", "language", "partition"))
        return {name: [row for row in comparisons if match(row)] for name, match in {
            "RuASD + ASVspoof 2019": lambda row: row["partition"] == "test",
            "RuDevices": lambda row: row["corpus"] == "RuDevices",
            "Английские аудиокниги": lambda row: row["corpus"].startswith("EngAudiobooksOriginal"),
        }.items()}

    def packed(self, name, folder, language):
        directory = self.reports / folder / name
        sample = directory / "sample.json"
        self.verify_report(read_json(directory / "benchmark.json"), sample)
        items = read_json(sample)["recordings"]
        pcm = directory / "sample.pcm"
        require(pcm.is_file(), f"Нет локального {pcm}")
        previous = csv_rows(directory / "predictions.csv")
        same_rows(items, previous, lambda row: row["id"])
        identity = self.identity(sample)
        result = []
        for start in range(0, len(items), 64):
            batch = items[start:start + 64]
            checkpoint = self.output / "checkpoints" / name / f"{start:05d}.json"
            if checkpoint.is_file():
                saved = read_json(checkpoint)
                require(saved["identity"] == identity and saved["ids"] == [row["id"] for row in batch],
                        f"Несовместимая контрольная точка {checkpoint}")
                scores = saved["scores"]
            else:
                spans, windows = packed.speech_windows(batch, pcm)
                logits = window_logits(self.model, self.encoder(windows)) if windows else []
                offset, scores = 0, []
                for row, (_, length) in zip(batch, spans, strict=True):
                    scores.append({"id": row["id"], "raw_score": float(np.median(logits[offset:offset + length]))
                                   if length else None})
                    offset += length
                write_json(checkpoint, {"identity": identity, "ids": [row["id"] for row in batch], "scores": scores})
            result.extend(scores)
            if len(result) % 512 == 0 or len(result) == len(items):
                print(f"{name}: {len(result)}/{len(items)}", flush=True)
        expected = [{**row, "corpus": name, "language": row.get("language", language),
                     "generator": row.get("attack")} for row in items]
        return paired_rows(expected, previous, result, verify=("label", "pcm16_sha256", "pcm_float_sha256"))

    def pyara(self):
        directory = self.reports / "speech-tf-pyara"
        sample_path = directory / "sample.json"
        self.verify_report(read_json(directory / "benchmark.json"), sample_path)
        sample = read_json(sample_path)
        items = sample["recordings"]
        source = self.downloads / "PyAra"
        nested = source / "data"
        if not (source / "labels.parquet").is_file() and (nested / "labels.parquet").is_file():
            source = nested
        require(digest_file(source / "labels.parquet") == sample["labels_sha256"], "Изменилась разметка PyAra")
        catalog = keyed(pyara.catalog(source), lambda row: row.id)
        require(all(row["id"] in catalog for row in items), "В PyAra нет ID зафиксированной выборки")
        original = [catalog[row["id"]] for row in items]
        decoded = pyara.decode_candidates(source, original)
        replay = [(row, *decoded[row.id]) for row in original]
        replay_manifest = pyara.recording_manifest(replay)
        for row, current in same_rows(items, replay_manifest, lambda row: row["id"]):
            for key in ("path", "label", "pcm16_sha256"):
                match_field(row, current, key)
        current = pyara.score_sample(replay, replay_manifest, self.encoder, self.model)
        expected = [{**row, "corpus": "PyAra", "language": "ru",
                     "generator": row["group"] if row["label"] == "fake" else None} for row in items]
        return paired_rows(expected, csv_rows(directory / "predictions.csv"), current,
                           verify=("label", "pcm16_sha256"))

    def codec(self, thresholds):
        directory = self.reports / "speech-tf-codecs"
        sample_path = directory / "sample.json"
        previous = read_json(directory / "benchmark.json")
        self.verify_report(previous, sample_path)
        sample = read_json(sample_path)
        ffmpeg = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True, timeout=30)
        compatible = (previous["variants"] == codecs.VARIANTS
                      and previous["ffmpeg"] == ffmpeg.stdout.splitlines()[0]
                      and previous["script_sha256"] == digest_file(Path(codecs.__file__))
                      and previous["codec_code_sha256"] == digest_file(Path(codecs.reencode_audio.__code__.co_filename)))
        require(previous["variants"] == codecs.VARIANTS, "Изменились настройки вариантов перекодирования")
        for name, spec in sample["sources"].items():
            folder, _ = PACKED[name]
            path = self.reports / folder / name / "sample.json"
            require(digest_file(path) == spec["sha256"], f"Изменились исходники перекодирования {name}")
            spec["manifest"] = str(path)
        output = self.output / "codecs"
        identity = {**self.identity(sample_path), "ffmpeg": ffmpeg.stdout.splitlines()[0],
                    "codec_code_sha256": digest_file(Path(codecs.reencode_audio.__code__.co_filename))}
        output.mkdir(parents=True, exist_ok=True)
        first = defaultdict(list)
        if compatible:
            for row in csv_rows(directory / "predictions.csv"):
                first[row["variant"]].append({**row, "raw_score": score_value(row),
                                             "source": {"label": row["label"]},
                                             "duration_seconds": float(row["duration_seconds"])})
        else:
            _, _, old_model = load_bundle(self.baseline, self.cache.device)
            for variant in codecs.VARIANTS:
                first[variant] = codecs.score_variant(variant, sample, output / "v1",
                                                      {**identity, "v1": self.v1_identity()},
                                                      self.encoder, old_model)
        second, paired = {}, []
        for variant in codecs.VARIANTS:
            second[variant] = codecs.score_variant(variant, sample, output / "v2", identity, self.encoder, self.model)
            expected = [{**row, "variant": variant, "language": sample["sources"][row["corpus"]]["language"],
                         "generator": row["attack"]} for row in sample["recordings"]]
            paired.extend(paired_rows(expected, first[variant], second[variant],
                                      key=lambda row: (row["corpus"], row["id"], row["variant"]), verify=("label",)))
        write_json(output / "predictions.json", paired)
        return {**{name: codecs.summarize(sample, versions, thresholds[name])
                   for name, versions in (("v1", first), ("v2", second))},
                "v1_reused": compatible,
                "by_variant": {name: summaries([row for row in paired if row["variant"] == name], thresholds)
                               for name in codecs.VARIANTS}}

    def artificial(self, thresholds):
        path = self.reports / "speech-tf-partial/benchmark.json"
        previous = read_json(path)
        self.verify_report(previous)
        require(previous["script_sha256"] == digest_file(Path(synthetic_partial.__file__)),
                "Изменился рецепт искусственных вставок")
        cases, sources = synthetic_partial.make_cases()
        require(sources == previous["sources"] and [case for case, _, _ in cases] == previous["cases"],
                "Изменились исходники или таймкоды искусственных вставок")
        result = []
        for case, control, synthetic in cases:
            for duration in (0, *synthetic_partial.DURATIONS):
                start = case["replacement_start_sample"]
                waveform = synthetic_partial.replace_range(control, synthetic, start, duration * SAMPLE_RATE) if duration else control
                truth = {"start_seconds": start / SAMPLE_RATE, "end_seconds": start / SAMPLE_RATE + duration} if duration else None
                score = synthetic_partial.score(waveform, self.encoder, self.model, thresholds["v2"])
                result.append({"case": case["id"], "language": case["language"], "duration": duration, "truth": truth,
                               **score, "best_iou": max((synthetic_partial.interval_iou(truth, region)
                                   for region in score["speech_localization"]["regions"]), default=0.) if truth else None})
        matched = same_rows(previous["predictions"], result, lambda row: (row["case"], row["duration"]))
        for a, b in matched:
            require(a["truth"] == b["truth"], "Изменился таймкод вставки")
        write_json(self.output / "partial/artificial-predictions.json", [{"v1": a, "v2": b} for a, b in matched])
        return {name: synthetic_partial.summarize(items) for name, items in
                (("v1", previous["predictions"]), ("v2", result))}

    def public(self, name, loader, thresholds):
        previous = read_json(self.reports / "speech-tf-partial-public" / name / "benchmark.json")
        self.verify_report(previous)
        folder = self.downloads / name
        source = read_json(folder / "download-manifest.json")
        require(source == previous["source"], f"Изменилась ревизия {name}")
        for filename, entry in source["files"].items():
            require((folder / filename).stat().st_size == entry["bytes"], f"Неполный файл {folder / filename}")
        pairs, payload = loader(folder, previous["preselected_pairs"])
        seen = {row["pcm_sha256"] for row in load_manifest(self.baseline / "manifest.json")["recordings"]}
        if name == "LlamaPartialSpoof":
            spade = self.reports / "speech-tf-partial-public/SPADE-RU/benchmark.json"
            if spade.is_file():
                seen.update(row["pcm16_sha256"] for row in read_json(spade)["predictions"] if row.get("pcm16_sha256"))
        replay = public_partial.examples(pairs, payload, seen, previous["audit"].get("natural_controls", 0), Counter())
        old, result, batch = previous["predictions"], [], []
        old_by_id = keyed(old, lambda row: row["id"])
        for row, pcm in replay:
            require(row["id"] in old_by_id, f"Новый ID {row['id']} в {name}")
            matched = old_by_id[row["id"]]
            for key in ("label", "pair_id", "pcm16_sha256"):
                match_field(matched, row, key)
            for key in ("truth", "splice"):
                require(identity_hash(matched.get(key)) == identity_hash(row.get(key)), f"Изменился {key} у {row['id']}")
            batch.append((row, pcm))
            if len(batch) >= public_partial.CHUNK:
                result.extend(public_partial.score_batch(batch, self.encoder, self.model, thresholds["v2"]))
                batch.clear()
        result.extend(public_partial.score_batch(batch, self.encoder, self.model, thresholds["v2"]))
        matched = same_rows(old, result, lambda row: row["id"])
        write_json(self.output / "partial" / f"{name}-predictions.json", [{"v1": a, "v2": b} for a, b in matched])
        return {version: public_partial.summarize(items, thresholds[version])
                for version, items in (("v1", old), ("v2", result))}


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def write_summary(output, report, notes):
    lines = ["# Сравнение речевых моделей v1 и v2", "",
             "MLP обучается на CPU на замороженных признаках XLS-R-300M. Для каждого окна используются среднее "
             "и стандартное отклонение слоёв 6, 12, 18 и 24. Модель требует не менее секунды речи в окне.",
             "",
             f"Порог логита v1 — **{report['thresholds']['v1']:.6f}**, v2 — **{report['thresholds']['v2']:.6f}**.",
             "", "| Набор | Файлов | Метрика | v1 | v2 | Δ, п. п. |", "|---|---:|---|---:|---:|---:|"]
    for name, values in report["tests"].items():
        group = values["overall"]
        for key, label in zip(METRICS, ("Accuracy", "Полнота", "FPR", "Покрытие"), strict=True):
            delta = group["delta_pp"][key]
            change = "—" if delta is None else f"{delta:+.2f}"
            lines.append(f"| {name} | {group['v2']['count']} | {label} | {percent(group['v1'].get(key))} | "
                         f"{percent(group['v2'].get(key))} | {change} |")
    main = report["tests"].get("RuASD + ASVspoof 2019")
    if main:
        accuracy = main["overall"]["v2"]["accuracy"]
        lines.extend(["", f"Ориентир ТЗ 85% accuracy на RuASD и ASVspoof 2019 "
                      f"{'достигнут' if accuracy >= .85 else 'не достигнут'} ({percent(accuracy)})."])
    if not report["detects_synthesis_at_target"]:
        lines.extend(["", "На валидации v2 полнота при ограничении FPR 5% составила 0%."])
    lines.extend(["", "## Локализация подмены", "",
                  "| Набор | Версия | Подмены | Пересечение | IoU ≥ 0,5 | Доля IoU ≥ 0,5 |",
                  "|---|---|---:|---:|---:|---:|"])
    for name, versions in report["partial"].items():
        for version, group in versions.items():
            insert = group["inserts"]["all"] if "inserts" in group else group["partial"]
            overlap = insert.get("overlap", insert.get("files_intersecting_truth"))
            iou = insert.get("iou_at_least_half", insert.get("files_with_event_iou_at_least_half"))
            lines.append(f"| {name} | {version} | {insert['count']} | {overlap} | {iou} | "
                         f"{percent(iou / insert['count'] if insert['count'] else None)} |")
    if report["codecs"]:
        lines.extend(["", "## Перекодирование", "", "| Кодек | Изменившие решение v1 | Изменившие решение v2 |",
                      "|---|---:|---:|"])
        for name in codecs.VARIANTS:
            if name == "original":
                continue
            left, right = (report["codecs"][version]["overall"][name]["paired"] for version in ("v1", "v2"))
            lines.append(f"| {name} | {left['changed']}/{left['count']} | {right['changed']}/{right['count']} |")
    if report["unavailable"]:
        lines.extend(["", "## Недоступные проверки", ""])
        lines.extend(f"- {name} — {reason}" for name, reason in report["unavailable"].items())
    text = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(text, encoding="utf-8")
    if notes is not None:
        notes.parent.mkdir(parents=True, exist_ok=True)
        notes.write_text(text + "\n[Протокол эксперимента](../docs/research/speech-tf-v2-run.md)\n", encoding="utf-8")


def reusable_comparison(previous, protocol, identity, thresholds):
    require(previous["protocol"] == protocol and previous["thresholds"] == thresholds
            and all(previous["v2"][key] == value for key, value in identity.items() if key != "runner_sha256"),
            "В папке уже есть отчёт для другого эксперимента. Укажите новый --output")
    if not previous["unavailable"]:
        return True
    require(previous["v2"]["runner_sha256"] == identity["runner_sha256"],
            "Протокол расчёта контрольных точек изменился. Укажите новый --output")
    return False


def evaluate(root, baseline, reports, output, downloads, device, *, prepare_main, notes=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest = root / "manifest.json"
    data = load_manifest(manifest)
    protocol = freeze_benchmarks(root, baseline, reports)
    require(digest_file(root / "benchmarks.freeze.json") == data["audit"]["v2"]["benchmarks_freeze_sha256"],
            "Модель использует другой протокол отложенной оценки")
    cache = FeatureCache(root, manifest, device)
    selection, extraction, model = load_bundle(root, cache.device, manifest=manifest)
    require(extraction == selection["extraction"] and "calibration_cohorts_sha256" in selection,
            "Требуется комплект v2 с замороженной новой валидацией и тем же устройством")
    require(digest_file(root / "bundle/validation.json") == selection["validation_sha256"],
            "Изменился отчёт выбора порога v2")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".evaluate.lock", timeout=0):
        encoder = FeatureEncoder(root, cache.device)
        run = Evaluation(baseline, root, reports, output, downloads, cache, selection, extraction, model, encoder)
        thresholds = {"v1": run.v1_identity()["threshold"], "v2": selection["threshold"]}
        report = {"thresholds": thresholds, "protocol": protocol, "v2": run.identity(manifest),
                  "detects_synthesis_at_target": selection["detects_synthesis_at_target"],
                  "tests": {}, "codecs": None, "partial": {}, "unavailable": {}}
        identity = report["v2"]
        comparison = output / "comparison.json"
        if comparison.is_file():
            previous = read_json(comparison)
            if reusable_comparison(previous, protocol, identity, thresholds):
                return previous

        def attempt(name, operation, *args):
            print(f"Сравнение v1 и v2 · {name}", flush=True)
            try:
                return operation(*args)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                report["unavailable"][name] = str(exc)
                print(f"{name} · {exc}", flush=True)

        def record(name, items):
            if items:
                write_json(output / "predictions" / f"{name}.json", items)
                report["tests"][name] = summaries(items, thresholds)

        result = attempt("RuASD, ASVspoof 2019, RuDevices и английские аудиокниги", run.main, prepare_main)
        if result:
            for name, items in result.items():
                record(name, items)
        for name, (folder, language) in PACKED.items():
            record(name, attempt(name, run.packed, name, folder, language))
        record("PyAra", attempt("PyAra", run.pyara))
        report["codecs"] = attempt("MP3, AAC и Opus", run.codec, thresholds)
        result = attempt("Искусственные вставки", run.artificial, thresholds)
        if result:
            report["partial"]["Искусственные вставки"] = result
        for name, loader in zip(PARTIAL, (public_partial.spade_pairs, public_partial.llama_pairs), strict=True):
            result = attempt(name, run.public, name, loader, thresholds)
            if result:
                report["partial"][name] = result
        report["accuracy_85_met"] = (report["tests"]["RuASD + ASVspoof 2019"]["overall"]["v2"]["accuracy"] >= .85
                                     if "RuASD + ASVspoof 2019" in report["tests"] else None)
        require(freeze_benchmarks(root, baseline, reports) == protocol and run.identity(manifest) == identity,
                "Файлы эксперимента изменились в ходе оценки")
        write_json(comparison, report)
        write_summary(output, report, notes)
        return report

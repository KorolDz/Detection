"""Paired local codec benchmark for the frozen XLS-R and Keras MLP."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.custom_augmentation import CODECS, reencode_audio
from media_verify.custom_data import stable_key
from media_verify.speech_benchmark import metrics
from media_verify.speech_external_data import duration_group
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import FeatureEncoder, extraction_device, load_bundle, window_logits, windows_for
from media_verify.speech_tf_data import DATA, SEED
from scripts.evaluate_pyara import write_predictions
from scripts.evaluate_speech_benchmarks import pc


REPORTS = PROJECT_ROOT / "reports"
OUTPUT = REPORTS / "speech-tf-codecs"
SOURCES = {
    "Dialogs-RU": ("speech-tf-real-speech", "ru", ("real",), ()),
    "AMI-IHM-EN": ("speech-tf-real-speech", "en", ("real",), ()),
    "Tiny-Voca-RU": ("speech-tf-synthetic-speech", "ru", ("fake",), ("Qwen3-TTS",)),
    "UncovAI-TTS-EN": ("speech-tf-synthetic-speech", "en", ("fake",), ("Dia2-2B", "Maya1", "MeloTTS")),
    "ASVspoof5": ("speech-tf-benchmarks-20k", "en", ("real", "fake"), ()),
}
VARIANTS = {"original": None, **{codec: list(config) for codec, config in CODECS.items()},
            "opus": ["libopus", "64k", "ogg"]}
CHUNK = 64


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_sample(reports, count, known):
    sources, recordings, seen = {}, [], set(known)
    for corpus, (previous, language, labels, generators) in SOURCES.items():
        manifest = reports / previous / corpus / "sample.json"
        pool = read_json(manifest)["recordings"]
        sources[corpus] = {"manifest": str(manifest), "sha256": digest_file(manifest), "language": language,
                           "generators": list(generators), "label_quotas": {label: count // len(labels) for label in labels}}
        for label, quota in sources[corpus]["label_quotas"].items():
            candidates = sorted((row for row in pool if row["label"] == label and not row["decode_error"]
                                 and (corpus != "ASVspoof5" or row["codec"] == "-")),
                                key=lambda row: (stable_key(f"{SEED}/codec/{corpus}/{row['id']}"), row["id"]))
            selected = 0
            for row in candidates:
                if row["pcm16_sha256"] in seen:
                    continue
                seen.add(row["pcm16_sha256"])
                fields = ("id", "label", "duration_seconds", "pcm_offset", "pcm16_sha256", "pcm_float_sha256")
                recordings.append({**{key: row[key] for key in fields}, "corpus": corpus,
                                   "attack": row.get("attack"), "speaker": row.get("speaker")})
                selected += 1
                if selected == quota:
                    break
            if selected != quota:
                raise ValueError(f"В {corpus} для класса {label} найдено {selected} из {quota} записей")
    return {"seed": SEED, "sources": sources, "recordings": recordings}


def prepare_windows(row, pcm_path, variant):
    with pcm_path.open("rb") as handle:
        handle.seek(row["pcm_offset"])
        payload = handle.read(4 * round(row["duration_seconds"] * SAMPLE_RATE))
    if hashlib.sha256(payload).hexdigest() != row["pcm_float_sha256"]:
        raise ValueError(f"Изменился контрольный сигнал {row['corpus']}/{row['id']}")
    pcm = np.frombuffer(payload, dtype="<f4").copy()
    if variant != "original":
        pcm = reencode_audio(pcm, variant)
    windows, detail = windows_for(pcm)
    return windows, detail["status"]


def score_variant(variant, sample, output, identity, encoder, model):
    rows = sample["recordings"]
    checkpoints = output / "checkpoints" / variant
    paths = {key: Path(source["manifest"]).with_name("sample.pcm") for key, source in sample["sources"].items()}
    batches, scored = [], []
    for start in range(0, len(rows), CHUNK):
        batch = rows[start:start + CHUNK]
        path = checkpoints / f"{start:05d}.json"
        if path.is_file():
            stored = read_json(path)
            if stored["identity"] != identity or stored["variant"] != variant:
                raise ValueError(f"Контрольная точка от другого запуска {path}")
            scored.extend(stored["scores"])
        else:
            batches.append((path, batch))

    def prepare(row):
        return prepare_windows(row, paths[row["corpus"]], variant)

    with ThreadPoolExecutor(max_workers=4) as workers, ThreadPoolExecutor(max_workers=1) as prefetch:
        def prepare_batch(batch):
            return list(workers.map(prepare, batch))

        if batches:
            pending = prefetch.submit(prepare_batch, batches[0][1])
        for index, (path, batch) in enumerate(batches):
            prepared = pending.result()
            if index + 1 < len(batches):
                pending = prefetch.submit(prepare_batch, batches[index + 1][1])
            windows = [window for group, _ in prepared for window in group]
            logits = window_logits(model, encoder(windows)) if windows else np.empty(0, dtype=np.float32)
            offset, scores = 0, []
            for row, (group, status) in zip(batch, prepared, strict=True):
                end = offset + len(group)
                raw = float(np.median(logits[offset:end])) if group else None
                scores.append({"corpus": row["corpus"], "id": row["id"],
                               "source": {"label": row["label"]}, "label": row["label"],
                               "variant": variant, "duration_seconds": row["duration_seconds"],
                               "attack": row["attack"], "status": status, "windows": len(group), "raw_score": raw})
                offset = end
            write_json(path, {"identity": identity, "variant": variant, "scores": scores})
            scored.extend(scores)
            if len(scored) % (CHUNK * 2) == 0 or len(scored) == len(rows):
                print(f"{variant}: {len(scored)}/{len(rows)}", flush=True)
    return scored


def verdict(row, threshold):
    raw = row["raw_score"]
    return "undecided" if raw is None else ("fake" if raw >= threshold else "real")


def paired_stats(original, variant, threshold):
    def key(row):
        return row["corpus"], row["id"], row["label"]

    before = {key(row): row for row in original}
    after = {key(row): row for row in variant}
    if len(before) != len(original) or len(after) != len(variant) or before.keys() != after.keys():
        raise ValueError("Варианты должны содержать один и тот же набор записей без дублей")
    transitions = defaultdict(Counter)
    deltas = []
    for identifier, first in before.items():
        second = after[identifier]
        left, right = verdict(first, threshold), verdict(second, threshold)
        transitions[first["label"]][f"{left}->{right}"] += 1
        if first["raw_score"] is not None and second["raw_score"] is not None:
            deltas.append(second["raw_score"] - first["raw_score"])
    changed = sum(n for group in transitions.values() for pair, n in group.items()
                  if pair.split("->")[0] != pair.split("->")[1])
    return {"count": len(before), "changed": changed, "scored_pairs": len(deltas),
            "median_score_delta": float(np.median(deltas)) if deltas else None,
            "median_absolute_score_delta": float(np.median(np.abs(deltas))) if deltas else None,
            "transitions_by_true_label": {label: dict(counts) for label, counts in transitions.items()}}


def summarize(sample, scores, threshold):
    groups = {"overall": lambda row: True}
    for corpus in sample["sources"]:
        groups[corpus] = lambda row, corpus=corpus: row["corpus"] == corpus
    for language in ("ru", "en"):
        groups[language.upper()] = lambda row, code=language: sample["sources"][row["corpus"]]["language"] == code
    durations = sorted({duration_group(row["duration_seconds"]) for row in scores["original"]})
    for duration in durations:
        groups[f"duration/{duration}"] = lambda row, group=duration: duration_group(row["duration_seconds"]) == group

    result = {}
    for name, matches in groups.items():
        by_variant = {variant: [row for row in rows if matches(row)] for variant, rows in scores.items()}
        result[name] = {}
        for variant, rows in by_variant.items():
            measures = metrics(rows, threshold)
            if len({row["label"] for row in rows}) == 1:
                measures["accuracy"] = measures["accuracy_ci95_wilson"] = None
            result[name][variant] = {"metrics": measures, "paired": paired_stats(by_variant["original"], rows, threshold)}
    return result


def write_summary(output, result):
    lines = ["# Парная проверка XLS-R + MLP на перекодировании", "",
             f"Порог `{result['threshold']}`, seed {SEED}, устройство `{result['extraction']['device']}`. "
             "Сравниваются одни и те же декодированные моносигналы 16 кГц. "
             "Для каждого сигнала оценены исходный PCM, MP3 48 кбит/с, AAC 40 кбит/с и Opus 64 кбит/с.", "",
             "ASVspoof 5 включает исходные записи с кодом `-` в опубликованном протоколе. "
             "В обоих TTS-корпусах класс задан происхождением. В UncovAI генератор не указан для отдельной записи. "
             "Сопоставление между корпусами отражает также различия в содержании, дикторах и условиях записи.", "",
             "Отказы входят в знаменатели accuracy и полноты. FPR считается среди настоящих записей с решением. "
             "Смены вердиктов включают переходы в отказ и выходы из отказа. "
             "Сдвиги балла рассчитаны по парам, в которых обе версии получили балл.", "",
             "| Выборка | Версия | Файлы | Accuracy | FPR | Полнота | Покрытие | Смены вердикта | Медиана сдвига балла |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, variants in result["groups"].items():
        if name.startswith("duration/"):
            continue
        for variant, item in variants.items():
            m, p = item["metrics"], item["paired"]
            delta = p["median_score_delta"]
            shift = "—" if delta is None else f"{delta:+.3f}"
            lines.append(f"| {name} | {variant} | {m['count']} | {pc(m['accuracy'])} | {pc(m['fpr'])} | "
                         f"{pc(m['fake_recall'])} | {pc(m['coverage'])} | {p['changed']} | {shift} |")
    lines.extend(["", "[Зафиксированная выборка](sample.json) · [Пофайловые оценки](predictions.csv) · "
                  "[Метрики и переходы вердиктов](benchmark.json) · [Протокол](../../docs/scripts/evaluate_speech_codecs.py.md)", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(output, count, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = extraction_device(device)
    training = DATA / "manifest.json"
    selection, extraction, model = load_bundle(DATA, device, manifest=training)
    if selection["model"] != "mlp":
        raise ValueError("Для проверки требуется зафиксированный XLS-R + MLP")
    known = {row["pcm_sha256"] for row in read_json(training)["recordings"]}
    sample = select_sample(REPORTS, count, known)
    path = output / "sample.json"
    if path.exists() and read_json(path) != sample:
        raise ValueError("Выборка изменилась. Укажите новый --output")
    write_json(path, sample)
    ffmpeg = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True, timeout=30)
    artifacts = (DATA / "bundle/selection.json", DATA / "bundle/mlp.keras", training)
    identity = {"sample_sha256": digest_file(path), "artifacts": {str(path): digest_file(path) for path in artifacts},
                "extraction": {**extraction, "device": device}, "ffmpeg": ffmpeg.stdout.splitlines()[0],
                "variants": VARIANTS, "script_sha256": digest_file(Path(__file__)),
                "codec_code_sha256": digest_file(Path(reencode_audio.__code__.co_filename))}
    print(f"Зафиксировано {len(sample['recordings'])} записей, порог {selection['threshold']}, {device}", flush=True)
    encoder = FeatureEncoder(DATA, device)
    scores = {variant: score_variant(variant, sample, output, identity, encoder, model) for variant in VARIANTS}
    if any(digest_file(Path(path)) != sha for path, sha in identity["artifacts"].items()):
        raise ValueError("Комплект модели изменился во время проверки")
    threshold = selection["threshold"]
    result = {"threshold": threshold, **identity, "groups": summarize(sample, scores, threshold)}
    write_predictions(output, [row for rows in scores.values() for row in rows], threshold)
    write_json(output / "benchmark.json", result)
    write_summary(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--per-corpus", type=int, default=200)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.per_corpus < 2 or args.per_corpus % 2:
        parser.error("--per-corpus должен быть положительным чётным числом")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / "evaluation.lock", timeout=0):
        evaluate(args.output, args.per_corpus, args.device)


if __name__ == "__main__":
    main()

"""Evaluate the frozen TensorFlow speech classifier on the local PyAra release."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.custom_data import decode_training_audio, stable_key
from media_verify.speech_benchmark import metrics
from media_verify.speech_external_data import duration_group, historical_hashes
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import FeatureEncoder, extraction_device, load_bundle, window_logits, windows_for
from media_verify.speech_tf_data import CUSTOM, DATA, EXTERNAL, XLSR

PYARA = Path("D:/Downloads/PyAra")
OUTPUT = PROJECT_ROOT / "reports/speech-tf-pyara"
SEED = 42
QUOTAS = {"real": 1000, **{f"alg_{index}": 200 for index in range(1, 6)}}


@dataclass(frozen=True)
class Recording:
    id: str
    source_path: str
    label: str
    group: str
    shard: str
    row_group: int
    offset: int


def catalog(folder):
    labels = pq.read_table(folder / "labels.parquet").to_pylist()
    by_id = {row["utterance_id"]: row["label"] for row in labels}
    if len(by_id) != len(labels):
        raise ValueError("Дубли идентификаторов в разметке PyAra")
    recordings = []
    for path in sorted(folder.glob("test-*.parquet")):
        with pq.ParquetFile(path) as parquet:
            for index in range(parquet.num_row_groups):
                table = parquet.read_row_group(index, columns=["path", "label", "notes"])
                for offset, row in enumerate(table.to_pylist()):
                    note = json.loads(row["notes"])
                    source_path = Path(row["path"])
                    identity = note["utterance_id"]
                    if identity != source_path.stem or row["label"] not in (0, 1) or by_id.pop(identity, None) != row["label"]:
                        raise ValueError(f"Несогласованная разметка PyAra: {identity}")
                    group = note["algorithm"] if row["label"] else "real"
                    if (group not in QUOTAS or (group == "real") != (row["label"] == 0)
                            or source_path.parent.name != ("Fake" if row["label"] else "Real")):
                        raise ValueError(f"Неизвестная группа PyAra: {source_path}")
                    recordings.append(Recording(identity, row["path"], "fake" if row["label"] else "real",
                                                group, path.name, index, offset))
    if by_id:
        raise ValueError(f"Не найдено аудио для {len(by_id)} меток PyAra")
    return recordings


def decode_wav(payload):
    with sf.SoundFile(io.BytesIO(payload)) as audio:
        original_rate = audio.samplerate
        native = original_rate == SAMPLE_RATE and audio.channels == 1 and audio.subtype == "PCM_16"
        if native:
            pcm = audio.read(dtype="int16").astype("<i2", copy=False)
    if not native:
        pcm = decode_training_audio(payload)
    if not 0 < len(pcm) <= 1200 * SAMPLE_RATE:
        raise ValueError("Пустой WAV или запись длиннее 20 минут")
    return original_rate, pcm


def decode_candidates(folder, recordings):
    by_shard = defaultdict(lambda: defaultdict(list))
    for row in recordings:
        by_shard[row.shard][row.row_group].append(row)
    decoded = {}
    for count, (shard, groups) in enumerate(sorted(by_shard.items()), 1):
        with pq.ParquetFile(folder / shard) as parquet:
            for index, requested in sorted(groups.items()):
                audio = parquet.read_row_group(index, columns=["audio"])["audio"]
                for row in requested:
                    try:
                        payload = audio[row.offset].as_py()["bytes"]
                        rate, pcm = decode_wav(payload)
                        decoded[row.id] = (rate, hashlib.sha256(pcm.tobytes()).hexdigest(), pcm, None)
                    except (OSError, ValueError, TypeError, sf.LibsndfileError, subprocess.SubprocessError) as exc:
                        decoded[row.id] = (None, None, None, str(exc)[-350:])
        if count % 20 == 0:
            print(f"PyAra WAV: {count}/{len(by_shard)} частей", flush=True)
    return decoded


def choose_sample(pools, decoded, known, quotas=QUOTAS):
    labels = defaultdict(set)
    for group_rows in pools.values():
        for row in group_rows:
            _, sha, _, _ = decoded[row.id]
            if sha:
                labels[sha].add(row.label)
    sample, excluded, seen = [], Counter(), set()
    for group, quota in quotas.items():
        accepted = 0
        for row in pools[group]:
            rate, sha, pcm, error = decoded[row.id]
            if sha and sha in known:
                excluded["historical_pcm"] += 1
            elif sha and len(labels[sha]) > 1:
                excluded["conflicting_labels"] += 1
            elif sha and sha in seen:
                excluded["duplicate_pcm"] += 1
            else:
                if sha:
                    seen.add(sha)
                sample.append((row, rate, sha, pcm, error))
                accepted += 1
                if accepted == quota:
                    break
    return sample, dict(excluded)


def prepare_sample(folder):
    recordings = catalog(folder)
    counts = Counter(row.group for row in recordings)
    print(f"Проверена разметка PyAra: {len(recordings)} записей, {dict(counts)}", flush=True)
    known, _ = historical_hashes(CUSTOM, XLSR)
    prior = json.loads(EXTERNAL.read_text(encoding="utf-8"))
    known.update(row["pcm16_sha256"] for row in prior["assets"])
    pools = defaultdict(list)
    for row in recordings:
        pools[row.group].append(row)
    for items in pools.values():
        items.sort(key=lambda row: (stable_key(f"{SEED}/PyAra/{row.id}"), row.id))
    if any(counts[name] < quota for name, quota in QUOTAS.items()):
        raise ValueError("В PyAra недостаточно записей для квот выборки")

    decoded = {}
    reserve = 24
    while True:
        shortlist = {name: pools[name][:quota + reserve] for name, quota in QUOTAS.items()}
        remaining = [row for items in shortlist.values() for row in items if row.id not in decoded]
        if not remaining:
            raise ValueError("После исключения известных дублей не удалось заполнить выборку PyAra")
        decoded.update(decode_candidates(folder, remaining))
        sample, exclusions = choose_sample(shortlist, decoded, known)
        if len(sample) == sum(QUOTAS.values()):
            return sample, {"catalog_counts": dict(counts), "screened_candidates": len(decoded),
                            "known_pcm_count": len(known), "exclusions_before_quotas": exclusions}
        reserve *= 2


def recording_manifest(sample):
    return [{"id": row.id, "path": row.source_path, "label": row.label, "group": row.group,
             "original_sample_rate": rate, "pcm16_sha256": sha,
             "duration_seconds": len(pcm) / SAMPLE_RATE if pcm is not None else None, "decode_error": error}
            for row, rate, sha, pcm, error in sample]


def score_sample(sample, manifest_rows, encoder, model):
    scored = []
    for start in range(0, len(sample), 32):
        batch = sample[start:start + 32]
        trace, windows = [], []
        for _, _, _, pcm, error in batch:
            if error is not None:
                status, count = "decode_error", 0
            else:
                current, detail = windows_for(pcm.astype(np.float32) / 32768)
                windows.extend(current)
                status, count = detail["status"], len(current)
            trace.append((status, count))
        scores = window_logits(model, encoder(windows)) if windows else []
        offset = 0
        for row, (status, count) in zip(manifest_rows[start:start + 32], trace, strict=True):
            raw = float(np.median(scores[offset:offset + count])) if count else None
            offset += count
            scored.append({**row, "status": status, "raw_score": raw, "source": {"label": row["label"]}})
        if len(scored) % 256 == 0 or len(scored) == len(sample):
            print(f"MLP: {len(scored)}/{len(sample)} записей", flush=True)
    return scored


def measured(items, threshold):
    result = metrics(items, threshold)
    if len({row["label"] for row in items}) == 1:
        result.update(accuracy=None, accuracy_ci95_wilson=None)
    return result


def summarize(scored, threshold):
    return {"overall": measured(scored, threshold), "statuses": dict(Counter(row["status"] for row in scored)),
            "by_generator": {name: measured([row for row in scored if row["group"] == name], threshold)
                             for name in QUOTAS},
            "by_original_sample_rate": {str(rate): measured([row for row in scored if row["original_sample_rate"] == rate], threshold)
                                        for rate in dict.fromkeys(row["original_sample_rate"] for row in scored)},
            "by_duration": {name: measured([row for row in scored if duration_group(row["duration_seconds"]) == name], threshold)
                            for name in sorted({duration_group(row["duration_seconds"]) for row in scored})}}


def write_predictions(output, scored, threshold):
    temp = output / "predictions.tmp.csv"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in scored[0] if key != "source"] + ["verdict"])
        writer.writeheader()
        for row in scored:
            record = {key: value for key, value in row.items() if key != "source"}
            raw = row["raw_score"]
            verdict = "inconclusive" if raw is None else ("suspected_fake" if raw >= threshold else "no_signs_found")
            writer.writerow({**record, "verdict": verdict})
    temp.replace(output / "predictions.csv")


def write_summary(output, report):
    def pct(value):
        return "—" if value is None else f"{value:.2%}"

    def row(name, value):
        return (f"| {name} | {value['count']} | {pct(value['accuracy'])} | {pct(value['fpr'])} | "
                f"{pct(value['fake_recall'])} | {pct(value['coverage'])} |")

    lines = ["# XLS-R + MLP на PyAra", "", f"Использован сохранённый порог `{report['threshold']}`.",
             "Выборка состоит из 1 000 настоящих и 1 000 синтетических файлов. Отказы входят в знаменатели accuracy и полноты.",
             "FPR рассчитан среди настоящих записей с решением. Метрики по исходной частоте показывают состав данных до ресемплинга.", "",
             "| Группа | Файлов | Accuracy | FPR | Полнота синтеза | Покрытие |", "|---|---:|---:|---:|---:|---:|",
             row("Вся выборка", report["overall"])]
    for group in ("by_generator", "by_original_sample_rate", "by_duration"):
        lines.extend(row(str(name), value) for name, value in report[group].items())
    lines.extend(["", "Контрольные суммы, исключения и матрица ошибок приведены в `benchmark.json`. "
                  "`predictions.csv` содержит пофайловые результаты.", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(dataset, output, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = extraction_device(device)
    files = [DATA / "bundle/selection.json", DATA / "manifest.json"]
    file_hashes = {path: digest_file(path) for path in files}
    selection, extraction, model = load_bundle(DATA, device, manifest=files[1])
    weights = DATA / "bundle" / f"{selection['model']}.keras"
    file_hashes[weights] = selection["model_sha256"]

    sample, audit = prepare_sample(dataset / "data")
    manifest_rows = recording_manifest(sample)
    frozen = {"dataset": str(dataset.resolve()), "seed": SEED, "quotas": QUOTAS,
              "labels_sha256": digest_file(dataset / "data/labels.parquet"), "audit": audit, "recordings": manifest_rows}
    path = output / "sample.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Состав зафиксированной выборки изменился. Укажите новый --output")
    if not path.exists():
        write_json(path, frozen)
    print(f"Зафиксированы {len(sample)} записей до инференса", flush=True)

    scored = score_sample(sample, manifest_rows, FeatureEncoder(DATA, device), model)
    if any(digest_file(file) != sha for file, sha in file_hashes.items()):
        raise ValueError("Веса, порог или манифест модели изменились во время оценки")
    threshold = selection["threshold"]
    report = {"model": selection["model"], "threshold": threshold, "device": device, "extraction": extraction,
              "model_artifacts_sha256": {str(file): sha for file, sha in file_hashes.items()},
              "sample_sha256": digest_file(path), "audit": audit, **summarize(scored, threshold)}
    write_predictions(output, scored, threshold)
    write_json(output / "benchmark.json", report)
    write_summary(output, report)
    return report["overall"]


def main():
    parser = argparse.ArgumentParser(description="Внешняя оценка сохранённого MLP на PyAra")
    parser.add_argument("--dataset", type=Path, default=PYARA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with FileLock(args.output / "evaluation.lock", timeout=0):
        result = evaluate(args.dataset, args.output, args.device)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

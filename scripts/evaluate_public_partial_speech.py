"""Benchmark the existing localization on paired SPADE and LlamaPartialSpoof audio."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.custom_data import stable_key
from media_verify.speech_localization import localize_speech
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import FeatureEncoder, extraction_device, load_bundle, window_logits, windows_for
from media_verify.speech_tf_data import DATA, SEED
from scripts.download_partial_speech import DOWNLOADS
from scripts.evaluate_partial_speech import replace_range
from scripts.evaluate_speech_benchmarks import decode_audio


OUTPUT = PROJECT_ROOT / "reports/speech-tf-partial-public"
GROUPS = ("SPADE-RU", "LlamaPartialSpoof")
CHUNK = 24


@dataclass(frozen=True)
class Pair:
    original: str
    edited: str
    group: str
    end: float
    regions: tuple[tuple[float, float], ...]


def frame_regions(labels, rate):
    if not labels or rate <= 0 or set(labels) != {0, 1}:
        raise ValueError("Ожидалась размеченная частичная подмена")
    edges = np.flatnonzero(np.diff([0, *labels, 0]))
    return tuple((float(a / rate), float(b / rate)) for a, b in zip(edges[::2], edges[1::2], strict=True))


def parse_llama(line):
    key, duration, label, *parts = line.split()
    duration = float(duration)
    frames = [(float(a), float(b), kind) for a, b, kind in (part.split("-") for part in parts)]
    last = 0.
    for start, end, kind in frames:
        if abs(start - last) > .001 or end <= start or kind not in {"bonafide", "spoof"}:
            raise ValueError(f"Непоследовательная разметка {key}")
        last = end
    if abs(last - duration) > .001 or label not in {"bonafide", "spoof"}:
        raise ValueError(f"Неверная длительность или класс {key}")
    return key, duration, label, tuple((a, b) for a, b, kind in frames if kind == "spoof"), len({kind for _, _, kind in frames})


def spade_pairs(folder, count):
    root = folder / "data"
    originals = [pq.ParquetFile(p) for p in sorted((root / "russian-original").glob("testing-*.parquet"))]
    edits = [pq.ParquetFile(p) for p in sorted((root / "russian-xtts-edited").glob("testing-*.parquet"))]
    ids = {key for f in originals for key in f.read(columns=["id"])["id"].to_pylist()}
    candidates = [row for f in edits for row in f.read(columns=["id", "mode", "original_labels"]).to_pylist()]
    if len(candidates) < count or {row["id"] for row in candidates} != ids or len(candidates) != len(ids):
        raise ValueError("Тестовые части SPADE неполны или пары не совпадают")
    candidates.sort(key=lambda row: stable_key(f"{SEED}/spade/{row['id']}"))
    selected = set()
    pairs = []
    for row in candidates[:count]:
        key, frames = row["id"], row["original_labels"]
        rate = frames["frame_rate"]
        pairs.append(Pair(key, f"{key}_edited", row["mode"], len(frames["labels"]) / rate,
                          frame_regions(frames["labels"], rate)))
        selected.add(key)

    payload = {}
    for files, suffix in ((originals, ""), (edits, "_edited")):
        for file in files:
            for batch in file.iter_batches(batch_size=16, columns=["id", "audio"]):
                for row in batch.to_pylist():
                    if row["id"] in selected:
                        payload[row["id"] + suffix] = row["audio"]["bytes"]
    return pairs, payload


def llama_pairs(folder, count):
    real_ids, candidates = {}, defaultdict(list)
    labels = folder / "label_R01TTS.0.a.txt"
    with labels.open(encoding="utf-8") as stream:
        for line in stream:
            key = line.split(maxsplit=1)[0]
            prefix, _, source = key.partition("_")
            if prefix in {"dev-clean", "test-clean"}:
                _, _, label, regions, _ = parse_llama(line)
                if label != "bonafide" or regions or source in real_ids:
                    raise ValueError(f"Неоднозначный исходник LlamaPartialSpoof: {key}")
                real_ids[source] = key
            elif prefix.endswith("-partial-cf"):
                _, duration, label, regions, types = parse_llama(line)
                if label == "spoof" and types == 2:
                    candidates[prefix.split("-")[1]].append((key, source, duration, regions))
    if len(candidates) != 6:
        raise ValueError("Ожидалось шесть генераторов LlamaPartialSpoof")

    used, pairs = set(), []
    quota = count // 6
    for generator, group in sorted(candidates.items()):
        group.sort(key=lambda row: stable_key(f"{SEED}/llama/{row[0]}"))
        selected = 0
        for key, source, duration, regions in group:
            if source in real_ids and source not in used:
                used.add(source)
                pairs.append(Pair(real_ids[source], key, generator, duration, regions))
                selected += 1
                if selected == quota:
                    break
        if selected != quota:
            raise ValueError(f"Для {generator} недостаточно пар")

    wanted = {key for pair in pairs for key in (pair.original, pair.edited)}
    payload = {}
    with tarfile.open(folder / "R01TTS.0.a.tgz", "r:*") as archive:
        for member in archive:
            key = Path(member.name).stem
            if member.isfile() and key in wanted:
                with archive.extractfile(member) as stream:
                    payload[key] = stream.read()
                wanted.remove(key)
                if not wanted:
                    break
    if wanted:
        raise ValueError(f"В архиве отсутствуют {len(wanted)} файлов из протокола")
    return pairs, payload


def clip_regions(regions, labelled_duration, duration):
    if abs(labelled_duration - duration) > .06:
        raise ValueError(f"Длительность разметки {labelled_duration:.4f} с, звук {duration:.4f} с")
    clipped = [(a, min(b, duration)) for a, b in regions if a < duration]
    if not clipped:
        raise ValueError("Разметка подмены лежит за пределами звука")
    return clipped


def natural_edit(waveform):
    start = len(waveform) // 4
    end = 3 * len(waveform) // 4
    length = 2 * SAMPLE_RATE
    return replace_range(waveform, waveform[end:end + length], start, length), (start / SAMPLE_RATE, (start + length) / SAMPLE_RATE)


def examples(pairs, payload, seen, natural_count, audit):
    with ThreadPoolExecutor(max_workers=4) as pool:
        decoded = pool.map(decode_audio, (payload[key] for pair in pairs for key in (pair.original, pair.edited)))
        for pair in pairs:
            (_, real), (_, edited) = next(decoded), next(decoded)
            try:
                truth = clip_regions(pair.regions, pair.end, len(edited) / SAMPLE_RATE)
            except ValueError:
                audit["excluded_label_duration"] += 1
                continue
            quantized = [np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2") for x in (real, edited)]
            hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in quantized]
            if any(sha in seen for sha in hashes) or hashes[0] == hashes[1]:
                audit["excluded_exact_pcm"] += 1
                continue
            seen.update(hashes)
            yield {"id": pair.original, "pair_id": pair.original, "group": pair.group, "label": "original", "truth": [],
                   "pcm16_sha256": hashes[0]}, real
            yield {"id": pair.edited, "pair_id": pair.original, "group": pair.group, "label": "partial", "truth": truth,
                   "pcm16_sha256": hashes[1]}, edited
            if audit["natural_controls"] < natural_count and len(real) >= 8 * SAMPLE_RATE:
                mixed, splice = natural_edit(real)
                yield {"id": f"{pair.original}/splice", "pair_id": pair.original, "group": pair.group,
                       "label": "natural_splice", "truth": [], "splice": splice}, mixed
                audit["natural_controls"] += 1


def score_batch(batch, encoder, model, threshold):
    windows, details = [], []
    for row, waveform in batch:
        current, detail = windows_for(waveform)
        windows.extend(current)
        details.append((row, detail, len(current), len(waveform) / SAMPLE_RATE))
    logits = window_logits(model, encoder(windows)) if windows else []
    offset = 0
    for row, detail, length, duration in details:
        scores = logits[offset:offset + length]
        accepted = iter(scores)
        for segment in detail["segments"]:
            if segment["status"] == "ok":
                segment["raw_score"] = float(next(accepted))
        offset += length
        local = localize_speech(detail["segments"], threshold)
        yield {**row, "duration_seconds": duration, "raw_score": float(np.median(scores)) if length else None,
               "predicted": [(r["start_seconds"], r["end_seconds"]) for r in local["regions"]]}


def intersection(first, second):
    return max(0., min(first[1], second[1]) - max(first[0], second[0]))


def total_length(regions):
    return sum(b - a for a, b in regions)


def best_iou(truth, predicted):
    return max((intersection(truth, p) / (total_length([truth, p]) - intersection(truth, p)) for p in predicted), default=0.)


def summarize(rows, threshold):
    result = {}
    for label in ("original", "partial", "natural_splice"):
        group = [r for r in rows if r["label"] == label]
        result[label] = {"count": len(group), "refused": sum(r["raw_score"] is None for r in group),
                         "local_alerts": sum(bool(r["predicted"]) for r in group),
                         "median_alerts": sum(r["raw_score"] is not None and r["raw_score"] >= threshold for r in group)}
    partial = [r for r in rows if r["label"] == "partial"]
    iou_by_file, event_ious = [], defaultdict(list)
    file_overlap = file_iou_half = 0
    for row in partial:
        truth, predicted = row["truth"], row["predicted"]
        overlap = sum(intersection(t, p) for t in truth for p in predicted)
        iou_by_file.append(overlap / (total_length(truth) + total_length(predicted) - overlap))
        event = [best_iou(t, predicted) for t in truth]
        file_overlap += any(value > 0 for value in event)
        file_iou_half += any(value >= .5 for value in event)
        for (a, b), iou in zip(truth, event, strict=True):
            seconds = b - a
            bucket = "<1" if seconds < 1 else ("1–2" if seconds < 2 else ("2–4" if seconds < 4 else "≥4"))
            event_ious[bucket].append(iou)
    result["partial"].update(files_intersecting_truth=file_overlap, files_with_event_iou_at_least_half=file_iou_half,
                             mean_union_iou=float(np.mean(iou_by_file)) if iou_by_file else None,
                             events={bucket: {"count": len(values), "overlap": sum(x > 0 for x in values),
                                              "iou_at_least_half": sum(x >= .5 for x in values)}
                                     for bucket, values in event_ious.items()})
    natural = {r["pair_id"] for r in rows if r["label"] == "natural_splice"}
    result["natural_splice"]["matched_original_alerts"] = sum(bool(r["predicted"]) for r in rows
                                                                if r["label"] == "original" and r["pair_id"] in natural)
    return result


def evaluate(downloads, output, count, natural_count, requested_device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = extraction_device(requested_device)
    train = DATA / "manifest.json"
    selection, extraction, model = load_bundle(DATA, device, manifest=train)
    if selection["model"] != "mlp":
        raise ValueError("Ожидалась текущая модель MLP")
    threshold = selection["threshold"]
    encoder = FeatureEncoder(DATA, device)
    seen = {r.get("pcm_sha256") for r in json.loads(train.read_text(encoding="utf-8"))["recordings"]}
    for name, load in zip(GROUPS, (spade_pairs, llama_pairs), strict=True):
        folder = downloads / name
        plan = folder / "download-manifest.json"
        source = json.loads(plan.read_text(encoding="utf-8"))
        for filename, entry in source["files"].items():
            if (folder / filename).stat().st_size != entry["bytes"]:
                raise ValueError(f"Неполный файл {filename}")
        pairs, payload = load(folder, count)
        print(f"{name} — отобрано {len(pairs)} пар, начинается оценка", flush=True)
        rows, batch, audit = [], [], Counter()
        for item in examples(pairs, payload, seen, natural_count, audit):
            batch.append(item)
            if len(batch) >= CHUNK:
                rows.extend(score_batch(batch, encoder, model, threshold))
                batch.clear()
                if len(rows) % (CHUNK * 8) == 0:
                    print(f"{name} — оценено {len(rows)} файлов", flush=True)
        if batch:
            rows.extend(score_batch(batch, encoder, model, threshold))
        grouped = {group: summarize([r for r in rows if r["group"] == group], threshold)
                   for group in sorted({r["group"] for r in rows})}
        target = output / name
        write_json(target / "benchmark.json", {"threshold": threshold, "seed": SEED, "source": source,
                   "selection_sha256": digest_file(DATA / "bundle/selection.json"), "model_sha256": selection["model_sha256"],
                   "device": device, "extraction": extraction, "preselected_pairs": count, "audit": audit,
                   "overall": summarize(rows, threshold), "by_group": grouped, "predictions": rows})
        print(f"{name} — готово {len(rows)} файлов", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", default=DOWNLOADS, type=Path)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--pairs", default=600, type=int)
    parser.add_argument("--natural", default=100, type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()
    if args.pairs <= 0 or args.pairs % 6 or args.natural < 0:
        parser.error("--pairs должно быть положительным кратным 6, --natural неотрицательным")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / "evaluation.lock", timeout=0):
        evaluate(args.downloads, args.output, args.pairs, args.natural, args.device)


if __name__ == "__main__":
    main()

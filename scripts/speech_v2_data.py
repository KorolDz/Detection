"""Freeze v1 benchmarks and prepare the additional speech v2 training records."""

import csv
import hashlib
import io
import json
import os
import re
import subprocess
from collections import Counter, defaultdict, deque
from itertools import chain
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from zipfile import ZipFile

import pyarrow.parquet as pq
import soundfile as sf
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.custom_data import stable_key
from media_verify.speech_external_data import duration_group
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_protocol import text_identity
from media_verify.speech_tf import save_array
from media_verify.speech_tf_data import DATA, SEED, load_manifest, rows
from scripts.download_music_tests import valid
from scripts.download_speech_v2 import CODEC, ODSS, XMAD, build_plan
from scripts.evaluate_pyara import decode_wav

V2 = PROJECT_ROOT / "data/speech-tf-v2"
REPORTS = PROJECT_ROOT / "reports"
OUTPUT = REPORTS / "speech-tf-v2"
PACKED = {
    "ASVspoof5": ("speech-tf-benchmarks-20k", "en"),
    "In-The-Wild": ("speech-tf-benchmarks-20k", "en"),
    "Dialogs-RU": ("speech-tf-real-speech", "ru"),
    "AMI-IHM-EN": ("speech-tf-real-speech", "en"),
    "Tiny-Voca-RU": ("speech-tf-synthetic-speech", "ru"),
    "UncovAI-TTS-EN": ("speech-tf-synthetic-speech", "en"),
}
PARTIAL = ("SPADE-RU", "LlamaPartialSpoof")
STRATA = [(language, label) for language in ("ru", "en") for label in ("real", "fake")]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_files(reports):
    paths = ["speech-tf/" + name for name in ("benchmark.json", "evaluation.freeze.json", "mlp-predictions.csv")]
    for parent in [*(f"{folder}/{name}" for name, (folder, _) in PACKED.items()),
                   "speech-tf-pyara", "speech-tf-codecs"]:
        paths += [f"{parent}/{name}" for name in ("sample.json", "benchmark.json", "predictions.csv")]
    paths += ["speech-tf-partial/benchmark.json",
              *(f"speech-tf-partial-public/{name}/benchmark.json" for name in PARTIAL)]
    return {path: digest_file(reports / path) if (reports / path).is_file() else None for path in paths}


def freeze_benchmarks(root, baseline, reports):
    protocol = {"version": 1, "baseline_manifest_sha256": digest_file(baseline / "manifest.json"),
                "baseline_selection_sha256": digest_file(baseline / "bundle/selection.json"),
                "references": benchmark_files(reports)}
    path = root / "benchmarks.freeze.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Изменился состав зафиксированных тестов v1")
    if not path.exists():
        write_json(path, protocol)
    return protocol


def identifier(value):
    return str(value).strip().casefold() if value is not None else ""


def original_id(value):
    value = identifier(value)
    common = re.search(r"common[_-]?voice[_-]ru[_-]\d+", value)
    if common:
        return common.group().replace("-", "_").replace("common_voice", "commonvoice")
    asv = re.search(r"(?<![a-z0-9])[tde]_\d{10}(?!\d)", value)
    if asv:
        return f"asvspoof5/{asv.group()}"
    return value or None


def keys(row):
    for field in ("pcm_sha256", "original_id", "text_sha256"):
        value = original_id(row.get(field)) if field == "original_id" else row.get(field)
        if value:
            yield field, value
    if speaker := identifier(row.get("speaker_id")):
        source = row["source"]
        corpus = "commonvoice-ru" if source.get("name") == "RuASD:CommonVoice" else source["corpus"].casefold()
        yield "speaker_id", (corpus, speaker)


def protected_keys(baseline, reports):
    protected = set()
    old = load_manifest(baseline / "manifest.json")
    protected.update(key for row in rows(old, "validation", "test", "external", "diagnostic")
                     for key in keys(row))
    external = [(name, reports / folder / name / "sample.json", "recordings") for name, (folder, _) in PACKED.items()]
    external += [("PyAra", reports / "speech-tf-pyara/sample.json", "recordings"),
                 *((name, reports / "speech-tf-partial-public" / name / "benchmark.json", "predictions")
                   for name in PARTIAL)]
    for corpus, path, table in external:
        if path.is_file():
            for row in read_json(path)[table]:
                protected.update(keys({"source": {"corpus": corpus}, "pcm_sha256": row.get("pcm16_sha256"),
                                       "original_id": row.get("original_id") or row["id"],
                                       "speaker_id": row.get("speaker"), "text_sha256": row.get("text_sha256")}))
    return protected


def candidate(dataset, corpus, language, label, identity, original, speaker, attack, text=None):
    return {"id": f"v2/{dataset.folder}/{identity}", "original_id": original_id(original),
            "speaker_id": identifier(speaker) or None, "text_sha256": text_identity(text),
            "source": {"id": f"v2/{dataset.folder}/{label}/{attack or 'real'}", "name": dataset.folder,
                       "corpus": corpus, "language": language, "label": label, "generator": attack}}


def xmad_records(path):
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        metadata = [PurePosixPath(name) for name in names if PurePosixPath(name).name == "meta.csv"
                    and PurePosixPath(name).parent.name.casefold() == "commonvoice-ru"]
        if len(metadata) != 1:
            raise ValueError("В ru.zip требуется один Common Voice RU meta.csv")
        meta = metadata[0]
        csv_rows = csv.DictReader(io.StringIO(archive.read(str(meta)).decode("utf-8-sig")))
        if not {"sample_name", "is_fake", "split", "speaker_id", "meta"} <= set(csv_rows.fieldnames or ()):
            raise ValueError("В XMAD отсутствует разметка исходного сплита")
        selected = {}
        for row in csv_rows:
            if identifier(row["split"]) != "train":
                continue
            label = {"0": "real", "1": "fake"}[row["is_fake"].strip()]
            clip = PurePosixPath(row["sample_name"].strip())
            if clip.name != str(clip) or not clip.suffix:
                raise ValueError(f"Некорректное имя XMAD: {clip}")
            attack = row["meta"].strip() if label == "fake" else None
            original = row.get("original_id") or row.get("source_id") or clip.stem
            member = str(meta.parent / label / clip)
            if member in selected:
                raise ValueError(f"Повтор клипа XMAD: {member}")
            selected[member] = candidate(XMAD, "CommonVoice-RU", "ru", label, f"{label}/{clip.stem}",
                                         original, row["speaker_id"], attack,
                                         row.get("text") or row.get("transcript") or row.get("sentence"))
        if not selected or set(selected).difference(names):
            raise ValueError("Звуковые файлы XMAD Common Voice train отсутствуют либо расходятся с CSV")
        for name in names:
            if name in selected:
                yield selected[name], archive.read(name)


def parquet_records(dataset, paths):
    fields = ["audio", "label"] + (["path", "notes"] if dataset == ODSS
                                  else ["utt_id", "origin_ds", "attacker", "speaker"])
    for path in paths:
        print(f"Кандидаты · {path.name}", flush=True)
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=fields):
                for row in batch.to_pylist():
                    if dataset == ODSS:
                        note = json.loads(row["notes"])
                        if note["source_corpus"] != "hifi-tts" or note["language"] != "en":
                            continue
                        label = {0: "real", 1: "fake"}[row["label"]]
                        stem = PurePosixPath(row["path"]).stem
                        record = candidate(ODSS, "Hi-Fi TTS", "en", label, note["utterance_id"],
                                           f"hifi-tts/{stem}", note["speaker"],
                                           note["generator"] if label == "fake" else None,
                                           note.get("text") or note.get("transcript"))
                    else:
                        if identifier(row["origin_ds"]) != "asvspoof5-train":
                            continue
                        label = {"bonafide": "real", "spoof": "fake"}[row["label"]]
                        method = row["attacker"]
                        identity = f"{method}/{row['utt_id']}"
                        record = candidate(CODEC, "ASVspoof5", "en", label, identity, row["utt_id"],
                                           row["speaker"], method if label == "fake" else None)
                        if label == "real":
                            record["codec"] = method
                    yield record, row["audio"]["bytes"]


def checked_inputs(downloads):
    inputs = {}
    missing = []
    for dataset, manifest in build_plan().items():
        folder = downloads / dataset.folder
        paths = [folder / name for name in manifest["files"]]
        missing.extend(str(path) for path in paths if not path.is_file())
        inputs[dataset] = (paths, manifest)
    if missing:
        raise FileNotFoundError(f"Не скачано файлов v2: {len(missing)}. Первый: {missing[0]}")
    for paths, manifest in inputs.values():
        for path, info in zip(paths, manifest["files"].values(), strict=True):
            if not valid(path, info):
                raise ValueError(f"Различаются размер или SHA-256: {path}")
    return inputs


def stage(records, pcm_file, protected, audit, *, train_keys=()):
    staged, seen_ids = [], set()
    for index, (row, payload) in enumerate(records, 1):
        if index % 10_000 == 0:
            print(f"Аудит новых записей · прочитано {index}, пригодных кандидатов {len(staged)}", flush=True)
        if row["id"] in seen_ids:
            raise ValueError(f"Дубль ID кандидата {row['id']}")
        seen_ids.add(row["id"])
        identities = set(keys(row))
        reasons = {field for field, value in identities if (field, value) in protected}
        if reasons:
            audit.update(reasons)
            staged.append({**row, "_blocked": True})
            continue
        previous = identities.intersection(train_keys)
        if previous:
            row["_old_train"] = True
        duplicate_reference = any(field in {"original_id", "text_sha256"} for field, _ in previous)
        try:
            _, pcm = decode_wav(payload)
        except (OSError, TypeError, ValueError, sf.LibsndfileError, subprocess.SubprocessError):
            audit["decode_error"] += 1
            continue
        if len(pcm) < SAMPLE_RATE:
            audit["shorter_than_one_second"] += 1
            continue
        payload = pcm.tobytes()
        row["pcm_sha256"] = hashlib.sha256(payload).hexdigest()
        if ("pcm_sha256", row["pcm_sha256"]) in protected:
            audit["pcm_sha256"] += 1
            staged.append({**row, "_blocked": True})
            continue
        if ("pcm_sha256", row["pcm_sha256"]) in train_keys:
            staged.append({**row, "_old_train": True, "_duplicate_train": True})
            audit["pcm_in_v1_train"] += 1
            continue
        if duplicate_reference:
            staged.append({**row, "_duplicate_train": True})
            audit["original_or_text_in_v1_train"] += 1
            continue
        staged.append({**row, "duration_seconds": len(pcm) / SAMPLE_RATE, "_offset": pcm_file.tell()})
        pcm_file.write(payload)
    return staged


def components(staged):
    parent = list(range(len(staged)))
    index = {}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(staged):
        for key in keys(row):
            previous = index.setdefault(key, i)
            parent[root(i)] = root(previous)
    groups = defaultdict(list)
    for i, row in enumerate(staged):
        groups[root(i)].append(row)
    return list(groups.values())


def ranking(row):
    return stable_key(f"{SEED}/speech-v2/{row['id']}"), row["id"]


def stratum(row):
    return row["source"]["language"], row["source"]["label"]


def stratified(pool, quota):
    buckets = defaultdict(list)
    for row in pool:
        source = row["source"]
        buckets[source["name"], source["generator"] or row.get("codec") or "",
                duration_group(row["duration_seconds"])].append(row)
    queues = deque(deque(sorted(buckets[key], key=ranking)) for key in sorted(buckets))
    selected = []
    while queues and len(selected) < quota:
        bucket = queues.popleft()
        selected.append(bucket.popleft())
        if bucket:
            queues.append(bucket)
    return selected


def split_candidates(staged, audit, *, train_quota=2000, validation_quota=300):
    pcm_labels = defaultdict(set)
    for row in staged:
        if row.get("pcm_sha256"):
            pcm_labels[row["pcm_sha256"]].add(row["source"]["label"])
    groups = sorted(components(staged), key=lambda group: min(map(ranking, group)))
    available = defaultdict(list)
    for group in groups:
        if any(row.get("_blocked") for row in group):
            audit["related_to_protected"] += sum(not row.get("_blocked") for row in group)
            continue
        seen = set()
        for row in sorted(group, key=ranking):
            if row.get("_duplicate_train"):
                continue
            sha = row["pcm_sha256"]
            if len(pcm_labels[sha]) > 1:
                audit["conflicting_pcm_labels"] += 1
            elif sha in seen:
                audit["duplicate_pcm"] += 1
            else:
                seen.add(sha)
                available[id(group)].append(row)
    totals = Counter(stratum(row) for group in groups for row in available[id(group)])
    goals = {key: min(validation_quota, max(1, totals[key] // 5)) for key in STRATA}
    held = Counter()
    pools = defaultdict(list)
    for group in groups:
        clips = available[id(group)]
        counts = Counter(stratum(row) for row in clips)
        can_hold = (not any(row.get("_old_train") for row in group)
                    and all(row["speaker_id"] for row in clips)
                    and any(held[key] < goals[key] for key in counts)
                    and all(held[key] + count < totals[key] for key, count in counts.items()))
        partition = "validation" if can_hold else "train"
        if can_hold:
            held.update(counts)
        for row in clips:
            pools[partition, stratum(row)].append(row)
    selected = []
    for partition, quota in (("train", train_quota), ("validation", validation_quota)):
        balanced = min(quota, *(len(pools[partition, key]) for key in STRATA))
        if not balanced:
            counts = {"/".join(key): len(pools[partition, key]) for key in STRATA}
            raise ValueError(f"Невозможно сбалансировать v2 {partition} по языкам и классам: {counts}")
        for key in STRATA:
            selected.extend((row, partition) for row in stratified(pools[partition, key], balanced))
    return selected


def prepare(root, baseline, downloads, reports):
    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    with FileLock(root / ".prepare.lock", timeout=0):
        freeze_benchmarks(root, baseline, reports)
        if manifest.is_file():
            return load_manifest(manifest)["audit"]
        inputs = checked_inputs(downloads)
        old = load_manifest(baseline / "manifest.json")
        protected = protected_keys(baseline, reports)
        train_keys = {key for row in rows(old, "train") for key in keys(row)}
        rejected = Counter()
        source_rows = chain(xmad_records(inputs[XMAD][0][0]),
                            parquet_records(ODSS, inputs[ODSS][0]),
                            parquet_records(CODEC, inputs[CODEC][0]))
        sources = {row["id"]: row for row in old["sources"]}
        for row in old["recordings"]:
            if row["path"]:
                row["path"] = Path(os.path.relpath(baseline / row["path"], root)).as_posix()
        new_counts, missing = Counter(), Counter()
        with TemporaryFile(dir=root) as pcm_file:
            staged = stage(source_rows, pcm_file, protected, rejected, train_keys=train_keys)
            selection = split_candidates(staged, rejected)
            for row, partition in selection:
                pcm_file.seek(row.pop("_offset"))
                row.pop("_old_train", None)
                pcm = np.frombuffer(pcm_file.read(2 * round(row["duration_seconds"] * SAMPLE_RATE)), dtype="<i2")
                sha = row["pcm_sha256"]
                if hashlib.sha256(pcm.tobytes()).hexdigest() != sha:
                    raise ValueError(f"Повреждён временный буфер {row['id']}")
                path = Path("pcm") / sha[:2] / f"{sha}.npy"
                save_array(root / path, pcm)
                source = row.pop("source")
                sources[source["id"]] = source
                old["recordings"].append({**row, "source_id": source["id"], "path": path.as_posix(),
                                           "npy_sha256": None})
                old["memberships"].append({"recording_id": row["id"], "partition": partition})
                new_counts[f"{partition}/{source['id']}"] += 1
                for field in ("speaker_id", "original_id", "text_sha256"):
                    if not row[field]:
                        missing[f"{partition}/{source['name']}/{field}"] += 1
        old["sources"] = list(sources.values())
        old["audit"]["v2"] = {"selected": dict(new_counts), "exclusions": dict(rejected),
                              "missing_metadata": dict(missing), "seed": SEED,
                              "benchmarks_freeze_sha256": digest_file(root / "benchmarks.freeze.json"),
                              "inputs": {dataset.folder: spec for dataset, (_, spec) in inputs.items()}}
        pending = root / "manifest.pending.json"
        write_json(pending, old)
        write_json(root / "freeze.json", {"manifest_sha256": digest_file(pending)})
        pending.replace(manifest)
        return old["audit"]

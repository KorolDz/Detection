"""Freeze a normalized local train, validation, and evaluation protocol for Keras."""

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT, SAMPLE_RATE
from .speech_external_data import external_freeze_path, read_external
from .speech_models import digest_file, write_json
from .speech_protocol import _historical_metadata, _speaker, protocol_rows, read_protocol, text_identity

DATA = PROJECT_ROOT / "data/speech-tf"
REPORTS = PROJECT_ROOT / "reports/speech-tf"
CUSTOM = PROJECT_ROOT / "data/custom/manifest.csv"
XLSR = PROJECT_ROOT / "data/speech-xlsr/manifest.json"
EXTERNAL = PROJECT_ROOT / "data/speech-external-20261121/local/manifest-repaired.json"
PARTITIONS = ("test", "external", "train", "validation", "diagnostic")
SEED = 42


def _keys(recording, source):
    for field in ("pcm_sha256", "original_id", "text_sha256"):
        if recording[field]:
            yield field, recording[field]
    if recording["speaker_id"]:
        yield "speaker_id", (source["corpus"], recording["speaker_id"])


def freeze_rows(candidates):
    """Keep holdouts first. Drop conflicting labels and known cross-split identities."""
    labels = defaultdict(set)
    for recording, source, _ in candidates:
        if recording["pcm_sha256"]:
            labels[recording["pcm_sha256"]].add(source["label"])
    sources, recordings, memberships = {}, [], []
    exclusions, counts, missing = Counter(), Counter(), Counter()
    occupied, seen_pcm = {}, set()
    priority = {name: index for index, name in enumerate(PARTITIONS)}
    for recording, source, partition in sorted(candidates, key=lambda item: priority[item[2]]):
        pcm = recording["pcm_sha256"]
        keys = list(_keys(recording, source))
        overlaps = [key[0] for key in keys if occupied.get(key, partition) != partition]
        if len(labels.get(pcm, ())) > 1:
            exclusions[f"{partition}/conflicting_labels"] += 1
            continue
        if overlaps or (pcm and pcm in seen_pcm):
            for field in overlaps or ["duplicate_pcm_within_partition"]:
                exclusions[f"{partition}/{field}"] += 1
            continue
        for key in keys:
            occupied[key] = partition
        if pcm:
            seen_pcm.add(pcm)
        sources[source["id"]] = source
        recordings.append(recording)
        memberships.append({"recording_id": recording["id"], "partition": partition})
        counts[f"{partition}/{source['language']}/{source['label']}"] += 1
        for field in ("original_id", "speaker_id", "text_sha256"):
            if not recording[field]:
                missing[f"{partition}/{field}"] += 1
    return {"sources": list(sources.values()), "recordings": recordings, "memberships": memberships,
            "audit": {"counts": dict(counts), "exclusions_by_reason": dict(exclusions),
                      "missing_metadata": dict(missing)}}


def _source(name, corpus, language, label):
    generator = name.split(":", 1)[-1] if label == "fake" and ":" in name else None
    return {"id": f"{language}/{label}/{name}", "name": name, "corpus": corpus, "language": language,
            "label": label, "generator": generator}


def _recording(identity, source, output, path, *, pcm=None, duration=None, file_sha=None,
               original=None, speaker=None, text=None):
    return {"id": identity, "source_id": source["id"], "pcm_sha256": pcm,
            "npy_sha256": file_sha, "path": Path(os.path.relpath(path.resolve(), output)).as_posix() if path else None,
            "duration_seconds": duration, "original_id": original, "speaker_id": speaker, "text_sha256": text}


def _inputs(custom, xlsr, external):
    return {str(path.resolve()): digest_file(path) for path in (custom, xlsr, external)}


def prepare_manifest(output=DATA, *, custom=CUSTOM, xlsr=XLSR, external=EXTERNAL):
    output = output.resolve()
    manifest = output / "manifest.json"
    inputs = _inputs(custom, xlsr, external)
    if manifest.exists():
        data = load_manifest(manifest)
        if data["inputs"] != inputs:
            raise ValueError("Входные манифесты изменились. Укажите новую папку эксперимента.")
        return data["audit"]
    if digest_file(xlsr) != json.loads((xlsr.parent / "freeze.json").read_text(encoding="utf-8"))["manifest_sha256"]:
        raise ValueError("Манифест XLS-R изменился")
    protocol = read_protocol(xlsr, verify_audio=False)
    outside = read_external(external)
    with custom.open(encoding="utf-8-sig", newline="") as handle:
        history = [row for row in csv.DictReader(handle) if row["domain"] in {"speech_ru", "speech_en"}]
    metadata = _historical_metadata(custom.parent.parent / "sources",
                                    {row["sha256"] for row in history if row["domain"] == "speech_ru"})
    candidates = []
    historical_train = {row["sha256"] for row in history if row["split"] == "train"}
    known_ru_overlap = 0
    for row in history:
        language = row["domain"].removeprefix("speech_")
        if row["split"] != "train" and (language, row["split"]) != ("en", "validation"):
            continue
        source = _source(row["source"], "RuASD" if language == "ru" else "ASVspoof2019", language, row["label"])
        path = custom.parent / row["path"]
        pcm = np.load(path, mmap_mode="r", allow_pickle=False)
        meta = metadata.get(row["sha256"], {})
        recording = _recording(f"custom/{row['sha256']}", source, output, path, pcm=row["sha256"],
            duration=pcm.size / SAMPLE_RATE, original=meta.get("sample_id"),
            speaker=row["group"] if language == "en" else _speaker(meta),
            text=text_identity(meta.get("ground_truth") or meta.get("true_lines") or meta.get("transcription")))
        candidates.append((recording, source, row["split"]))
    for origin, partition in (("validation", "validation"), ("golos_control", "validation"),
                              ("ru_test", "test"), ("en_control", "test")):
        for row in protocol_rows(protocol, origin):
            if origin == "validation" and row["sha256"] in historical_train:
                known_ru_overlap += 1
                continue
            parent = row["source"]
            source = _source(parent["name"], parent["corpus"], parent["language"], parent["label"])
            recording = _recording(f"xlsr/{row['sha256']}", source, output, xlsr.parent / row["path"],
                pcm=row["sha256"], duration=row["duration_seconds"], original=row["original_id"],
                speaker=row["speaker_id"], text=row["text_sha256"])
            candidates.append((recording, source, partition))
    sources = {row["id"]: row for row in outside["sources"]}
    assets = {row["id"]: row for row in outside["assets"]}
    for row in outside["observations"]:
        parent = sources[row["source_id"]]
        if parent["label"] not in {"real", "fake"}:
            continue
        source = _source(parent["id"], parent["cohort"], parent["language"], parent["label"])
        source["generator"] = parent["generator"]
        asset = assets.get(row["asset_id"], {})
        recording = _recording(f"local/{row['id']}", source, output,
            external.parent / asset["path"] if asset else None, pcm=asset.get("pcm16_sha256"),
            duration=asset.get("duration_seconds", row["duration_seconds"]), file_sha=asset.get("npy_sha256"),
            original=f"{parent['id']}/{row['relative_path']}", speaker=row["speaker_id"], text=row["text_sha256"])
        candidates.append((recording, source, "external" if parent["id"] in {"rudevices", "engbooks"} else "diagnostic"))
    data = {"version": 1, "seed": SEED, "inputs": inputs, "external_freeze_sha256": digest_file(external_freeze_path(external)),
            **freeze_rows(candidates)}
    data["audit"]["ru_validation_pcm_in_custom_train"] = known_ru_overlap
    for partition in ("train", "validation", "test"):
        expected = {(language, label) for language in ("ru", "en") for label in ("real", "fake")}
        actual = {(row["source"]["language"], row["source"]["label"]) for row in rows(data, partition)}
        if expected != actual:
            raise ValueError(f"После проверки пересечений в {partition} отсутствуют класс или язык")
    staged = output / "manifest.pending.json"
    write_json(staged, data)
    write_json(output / "freeze.json", {"manifest_sha256": digest_file(staged)})
    staged.replace(manifest)
    return data["audit"]


def load_manifest(manifest):
    freeze = json.loads((manifest.parent / "freeze.json").read_text(encoding="utf-8"))
    if digest_file(manifest) != freeze["manifest_sha256"]:
        raise ValueError("Зафиксированный манифест TensorFlow изменился")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Несовместимая версия манифеста TensorFlow")
    return data


def rows(data, *partitions):
    sources = {source["id"]: source for source in data["sources"]}
    recordings = {recording["id"]: recording for recording in data["recordings"]}
    return [{**recordings[item["recording_id"]], "partition": item["partition"],
             "source": sources[recordings[item["recording_id"]]["source_id"]]}
            for item in data["memberships"] if item["partition"] in partitions]


def read_samples(manifest, row):
    if row["path"] is None:
        return np.empty(0, dtype=np.float32)
    path = manifest.parent / row["path"]
    pcm = np.load(path, allow_pickle=False)
    if pcm.ndim != 1 or not pcm.size or pcm.size / SAMPLE_RATE != row["duration_seconds"]:
        raise ValueError(f"Формат или длительность PCM изменились: {path}")
    if pcm.dtype == np.dtype("<i2"):
        if hashlib.sha256(pcm.tobytes()).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"SHA-256 PCM изменился: {path}")
        return pcm.astype(np.float32) / 32768
    if pcm.dtype == np.dtype("<f4") and digest_file(path) == row["npy_sha256"]:
        return pcm
    raise ValueError(f"Формат или SHA-256 float PCM изменились: {path}")

"""Read-only local corpora, duration-balanced sampling and frozen external manifests."""

import csv
import hashlib
import json
import random
import subprocess
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import PROJECT_ROOT
from .media import decode_media
from .speech_models import digest_file, write_json
from .speech_protocol import text_identity

SEED = 42
AUDIO_SUFFIXES = {".wav", ".flac", ".webm", ".m4a", ".mp3", ".ogg", ".opus", ".aac"}
_ASSET_WRITE_LOCK = threading.Lock()


def duration_group(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    for boundary, name in [(1, "<1"), (2, "1-2"), (4, "2-4"), (8, "4-8")]:
        if seconds < boundary:
            return name
    return ">=8"


def local_sources(downloads: Path, dfbench: Path) -> list[dict]:
    """Labels originate from user-supplied directories, never detector outputs."""
    sources = []

    def add(key, cohort, root, label, language, limit=0, group_kind=None, generator=None, provenance=None):
        sources.append(dict(id=key, cohort=cohort, root=str(root.resolve()), label=label, language=language,
                            limit=limit, group_kind=group_kind, generator=generator,
                            provenance=provenance or "user-provided directory labels; publisher unverified"))

    for label in ("real", "fake"):
        add("archive:" + label, "archive", downloads / "archive/deepfake_audio_dataset_jay15k" / label,
            label, "und", 1000)
    add("vctk", "VCTK", downloads / "archive (1)/VCTK-Corpus/VCTK-Corpus/wav48", "real", "en", 1000,
        "speaker", provenance="local CSTR VCTK v0.80 README and speaker-info.txt")
    add("rudevices", "RuDevices", downloads / "RuDevices", "real", "ru", 2000,
        provenance="SOVA RuDevices, https://github.com/sovaai/sova-dataset; no speaker IDs")
    add("engbooks", "EngAudiobooksOriginal-part48", downloads / "EngAudiobooksOriginal-part48", "real", "en", 1000,
        "book", provenance="SOVA EngAudiobooksOriginal; book IDs are not speaker IDs")
    archive2 = downloads / "archive (2)"
    for directory in sorted(archive2.iterdir()) if archive2.is_dir() else []:
        if directory.is_dir():
            real = directory.name == "real_samples"
            add("archive2:" + directory.name, "archive (2)", directory, "real" if real else "fake", "und",
                generator=None if real else directory.name)
    add("v25_en", "v25-fake-multilingual-synthetic-tts-en_001",
        downloads / "v25-fake-multilingual-synthetic-tts-en_001", "fake", "en",
        provenance="user-provided folder explicitly marked synthetic TTS en; publisher unverified")
    add("dfbench", "DFBench Speech25", dfbench / "dataset", None, "und",
        provenance="DFBench/DFBench_Speech25 b2cef805bd8da5489251e2dc25a66ef4ed15ff04; ground truth hidden")
    return sources


def header_row(item: tuple[Path, dict]) -> dict:
    path, source = item
    relative = path.relative_to(source["root"]).as_posix()
    seconds, error = None, None
    try:
        info = sf.info(path)
        seconds = info.frames / info.samplerate
    except (RuntimeError, OSError) as exc:
        # Compressed formats unsupported by libsndfile are decoded later by FFmpeg.
        error = str(exc)[:200]
    group = path.parent.name if source["group_kind"] else None
    text = path.with_suffix(".txt")
    if source["id"] == "vctk":
        text = Path(source["root"]).parent / "txt" / path.parent.name / text.name
    return dict(relative_path=relative, duration_seconds=seconds, header_error=error, group_id=group,
                speaker_id=group if source["group_kind"] == "speaker" else None,
                text_path=str(text) if text.is_file() else None)


def balanced_sample(rows: list[dict], limit: int, seed: int = SEED) -> list[dict]:
    """Round-robin duration bins, and available speaker/book groups within each bin."""
    if limit <= 0 or limit >= len(rows):
        return sorted(rows, key=lambda row: row["relative_path"])
    rng = random.Random(seed)
    bins = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda row: row["relative_path"]):
        bins[duration_group(row["duration_seconds"])][row.get("group_id") or "unknown"].append(row)
    queues = {}
    for name, groups in sorted(bins.items()):
        group_queues = []
        for _, items in sorted(groups.items()):
            rng.shuffle(items)
            group_queues.append(deque(items))
        rng.shuffle(group_queues)
        merged = deque()
        while group_queues:
            remaining = []
            for queue in group_queues:
                merged.append(queue.popleft())
                if queue:
                    remaining.append(queue)
            group_queues = remaining
        queues[name] = merged
    selected = []
    while len(selected) < limit:
        for name in sorted(queues):
            if queues[name] and len(selected) < limit:
                selected.append(queues[name].popleft())
    return selected


def historical_hashes(custom: Path, speech: Path) -> tuple[set, set]:
    hashes, texts = set(), set()
    if custom.is_file():
        with custom.open(encoding="utf-8", newline="") as stream:
            hashes.update(row["sha256"] for row in csv.DictReader(stream))
    if speech.is_file():
        old = json.loads(speech.read_text(encoding="utf-8"))
        hashes.update(row["sha256"] for row in old["recordings"])
        texts.update(row["text_sha256"] for row in old["recordings"] if row.get("text_sha256"))
    return hashes, texts


def decode_observation(item: tuple[dict, dict, Path]) -> tuple[dict, dict | None]:
    row, source, output = item
    path = Path(source["root"]) / row["relative_path"]
    observation = {"id": hashlib.sha256(f"{source['id']}:{row['relative_path']}".encode()).hexdigest(),
                   "source_id": source["id"], **row, "file_sha256": digest_file(path), "asset_id": None,
                   "error": None, "text_sha256": None}
    if row["text_path"]:
        observation["text_sha256"] = text_identity(Path(row["text_path"]).read_text(encoding="utf-8-sig"))
    try:
        audio = decode_media(path)
        waveform = audio.samples.astype("<f4", copy=False)
        identity = hashlib.sha256(waveform.tobytes()).hexdigest()
        # Match the historical pipeline exactly, including integer-resampler rounding.
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
                              "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                             capture_output=True, check=True, timeout=180).stdout
        pcm_hash = hashlib.sha256(pcm).hexdigest()
        target = output / "audio" / (identity + ".npy")
        # Windows cannot replace an asset while another worker is hashing it.
        # Publish once under a lock and reuse an already complete identical asset.
        with _ASSET_WRITE_LOCK:
            existing = np.load(target, allow_pickle=False) if target.is_file() else None
            if existing is None or hashlib.sha256(existing.tobytes()).hexdigest() != identity:
                temporary = target.with_name(observation["id"] + ".tmp.npy")
                np.save(temporary, waveform, allow_pickle=False)
                temporary.replace(target)
            npy_hash = digest_file(target)
        asset = {"id": identity, "path": "audio/" + target.name, "pcm16_sha256": pcm_hash,
                 "duration_seconds": audio.duration, "npy_sha256": npy_hash}
        observation.update(asset_id=identity, duration_seconds=audio.duration)
        return observation, asset
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        observation["error"] = str(exc)[-500:]
        return observation, None


def prepare_external(downloads: Path, dfbench: Path, output: Path, *, sources: list[dict] | None = None,
                     workers: int = 8) -> Path:
    """Select before VAD/inference. Refusals and decode failures stay in the manifest."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "audio").mkdir(exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        read_external(manifest)
        return manifest
    sources = sources if sources is not None else local_sources(downloads, dfbench)
    selection_path = output / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection["sources"] != sources:
            raise ValueError("External source configuration changed; use a new output directory")
    else:
        selection = {"seed": SEED, "sources": sources, "rows": [], "population": {}}
        for source in sources:
            root = Path(source["root"])
            if not root.is_dir():
                raise ValueError(f"Corpus not found: {root}")
            paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES and p.is_file())
            if not paths:
                raise ValueError(f"No audio in {root}")
            catalog_path = output / (source["id"].replace(":", "-") + "-catalog.json")
            if catalog_path.exists():
                catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
                if catalog["files"] != [p.relative_to(root).as_posix() for p in paths]:
                    raise ValueError("Corpus contents changed during preparation")
                rows = catalog["rows"]
            else:
                print(f"Catalog {source['id']}: {len(paths)} files", flush=True)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    rows = list(executor.map(header_row, ((path, source) for path in paths)))
                write_json(catalog_path, {"files": [p.relative_to(root).as_posix() for p in paths], "rows": rows})
            selected = balanced_sample(rows, source["limit"])
            selection["population"][source["id"]] = {"total": len(rows), "selected": len(selected),
                "duration_bins": {name: sum(duration_group(r["duration_seconds"]) == name for r in rows)
                                  for name in ["<1", "1-2", "2-4", "4-8", ">=8", "unknown"]}}
            selection["rows"].extend({"source_id": source["id"], **row} for row in selected)
            print(f"Selected {source['id']}: {len(selected)}/{len(rows)}", flush=True)
        write_json(selection_path, selection)
    source_index = {s["id"]: s for s in sources}
    prior_pcm, prior_text = historical_hashes(PROJECT_ROOT / "data/custom/manifest.csv",
                                              PROJECT_ROOT / "data/speech-xlsr/manifest.json")
    assets, observations = {}, []
    checkpoint = output / "decoded"
    checkpoint.mkdir(exist_ok=True)

    def resume(row):
        key = hashlib.sha256(f"{row['source_id']}:{row['relative_path']}".encode()).hexdigest()
        cached = checkpoint / (key + ".json")
        if cached.is_file():
            result = json.loads(cached.read_text(encoding="utf-8"))
            path = Path(source_index[row["source_id"]]["root"]) / row["relative_path"]
            asset = result["asset"]
            if digest_file(path) == result["observation"]["file_sha256"] and (
                    asset is None or (output / asset["path"]).is_file()):
                return result["observation"], asset
        observation, asset = decode_observation((row, source_index[row["source_id"]], output))
        write_json(cached, {"observation": observation, "asset": asset})
        return observation, asset

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, (observation, asset) in enumerate(executor.map(resume, selection["rows"])):
            observations.append(observation)
            if asset:
                assets[asset["id"]] = asset
            if (index + 1) % 500 == 0:
                print(f"Decoded {index + 1}/{len(selection['rows'])}", flush=True)
    labels = defaultdict(set)
    for row in observations:
        if row["asset_id"]:
            labels[assets[row["asset_id"]]["pcm16_sha256"]].add(source_index[row["source_id"]]["label"])
    for row in observations:
        pcm_hash = assets[row["asset_id"]]["pcm16_sha256"] if row["asset_id"] else None
        row.update(historical_pcm_overlap=pcm_hash in prior_pcm,
                   historical_text_overlap=row["text_sha256"] in prior_text,
                   conflicting_labels={"real", "fake"}.issubset(labels[pcm_hash]) if pcm_hash else False)
    document = {"version": 1, "seed": SEED, "sources": sources, "assets": list(assets.values()),
                "observations": observations, "population": selection["population"],
                "selection_sha256": digest_file(selection_path), "preparation_code_sha256": digest_file(Path(__file__)),
                "audio_storage": "mono 16kHz float32, identical to local analyze decoder",
                "overlap_hash": "separate FFmpeg mono 16kHz s16le, same as historical preparation",
                "limitations": ["Duration-stratified samples do not estimate natural corpus prevalence.",
                    "Unknown speakers and unknown training corpora prevent claims of speaker/training independence.",
                    "Directory labels are supplied by the user; und means language not verified.",
                    "DFBench ground truth is hidden; accuracy cannot be computed."]}
    write_json(manifest, document)
    write_json(output / "freeze.json", {"manifest_sha256": digest_file(manifest),
                                        "selection_sha256": document["selection_sha256"], "predictions_used": False})
    return manifest


def read_external(path: Path) -> dict:
    freeze = json.loads(external_freeze_path(path).read_text(encoding="utf-8"))
    if digest_file(path) != freeze["manifest_sha256"]:
        raise ValueError("Frozen external manifest changed")
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = {row["id"] for row in data["sources"]}
    assets = {row["id"] for row in data["assets"]}
    if len(sources) != len(data["sources"]) or len(assets) != len(data["assets"]):
        raise ValueError("Duplicate source/asset keys")
    seen = set()
    for row in data["observations"]:
        if row["id"] in seen or row["source_id"] not in sources or (row["asset_id"] and row["asset_id"] not in assets):
            raise ValueError("Invalid observation references")
        seen.add(row["id"])
    for asset in data["assets"]:
        relative = Path(asset["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe asset path")
    return data


def external_freeze_path(manifest: Path) -> Path:
    return manifest.with_name("freeze.json" if manifest.name == "manifest.json" else manifest.stem + ".freeze.json")

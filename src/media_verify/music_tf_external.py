"""Match pinned ArtifactBench test IDs and artist-disjoint FMA controls."""

import hashlib
import re
import tempfile
import unicodedata
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import music_tf as music
from .media import MediaError, decode_media
from .music_tf_training import pcm_hash, write_features

REVISION = "7d0cd354151f8a5f21f0af30e987681ec9ebd05b"
MANIFEST = "v1.1/artifactbench_v1.1_test_purged.json"
SOURCES = {"suno_cdn_latest", "udio_cdn_latest", "mom_yue"}


def catalog_key(value):
    match = re.fullmatch(r"([a-f0-9]{16})(?:_.*)?", value)
    return match.group(1) if match else value


def artifact_ids(manifest):
    result = {}
    for row in manifest["tracks"]:
        if row["label"] == "ai" and row["source"] in SOURCES and row["bench_origin"] == "test":
            key = catalog_key(row["track_id"])
            if key in result:
                raise ValueError(f"Неоднозначный ID ArtifactBench {key}")
            result[key] = row
    return result


def artist_key(name):
    return " ".join(unicodedata.normalize("NFKC", str(name)).casefold().split())


def prepare_external(downloads, fma, output, protocol):
    folder = downloads / "ArtifactBench-Music"
    manifest = folder / "download-manifest.json"
    if not manifest.is_file():
        raise ValueError("Сначала скачайте ArtifactBench командой python -m scripts.download_music_tests")
    info = music.read_json(manifest)
    if info["revision"] != REVISION or MANIFEST not in info["files"]:
        raise ValueError("Требуется закреплённый выпуск ArtifactBench v1.1")
    for name, details in info["files"].items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or path.stat().st_size != details["bytes"]:
            raise ValueError(f"Неполный или некорректный файл {name}")
    targets = artifact_ids(music.read_json(folder / MANIFEST))
    local = protocol["recordings"] + protocol["excluded"]
    known_pcm = {r["pcm16_sha256"] for r in local}
    known_ids = {catalog_key(str(r.get("track_id") or r.get("original_id"))) for r in local
                 if r.get("track_id") or r.get("original_id")}
    known_artists = {artist_key(r["group"].split(":", 1)[-1]) for r in local if r["group"].startswith("archive-artist:")}
    rows = []
    skipped = Counter()
    cache = output / "pcm"
    cache.mkdir(parents=True, exist_ok=True)

    def add(key, raw, suffix, label, source, group, genre, staging):
        if key in known_ids:
            skipped["known_id"] += 1
            return False
        temp = staging / ("audio" + suffix)
        temp.write_bytes(raw)
        try:
            samples = decode_media(temp, sample_rate=music.RATE).samples
        except MediaError:
            skipped["decode"] += 1
            return False
        sha = pcm_hash(samples)
        if sha in known_pcm:
            skipped["pcm_overlap"] += 1
            return False
        known_pcm.add(sha)
        known_ids.add(key)
        path = f"pcm/{sha}.npy"
        write_features(output / path, samples)
        rows.append({"path": path, "track_id": key, "label": label, "source": source, "group": group,
                     "pcm16_sha256": sha, "genre": genre, "generator": group if label == "fake" else None,
                     "duration_seconds": len(samples) / music.RATE})
        return True

    from pathlib import Path
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        pending = dict(targets)
        for name in sorted(info["files"]):
            if not name.endswith(".parquet"):
                continue
            file = pq.ParquetFile(folder / name)
            if not any(key in pending for key in file.read(columns=["track_id"])["track_id"].to_pylist()):
                continue
            for batch in file.iter_batches(batch_size=8, columns=["track_id", "audio_bytes", "format"]):
                for row in batch.to_pylist():
                    key = row["track_id"]
                    if key not in pending:
                        continue
                    ref = pending.pop(key)
                    suffix = "." + row["format"].lower().lstrip(".")
                    if suffix not in {".flac", ".wav", ".mp3", ".ogg", ".m4a"}:
                        raise ValueError(f"Неизвестный формат ArtifactBench {suffix}")
                    add(key, row["audio_bytes"], suffix, "fake", ref["source"], ref["generator"], None, staging)
        positives = len(rows)
        if not positives:
            raise ValueError("В аудиошардах отсутствуют пригодные тестовые записи Suno, Udio и Yue")

        with zipfile.ZipFile(fma / "fma_metadata.zip") as metadata:
            with metadata.open("fma_metadata/tracks.csv") as stream:
                tracks = pd.read_csv(stream, header=[0, 1], index_col=0, low_memory=False)
        with zipfile.ZipFile(fma / "fma_small.zip") as archive:
            names = sorted((name for name in archive.namelist() if name.endswith(".mp3")),
                           key=lambda name: hashlib.sha256(f"{music.SEED}/{name}".encode()).digest())
            for name in names:
                track = Path(name).stem
                row = tracks.loc[int(track)]
                raw_artist = row[("artist", "name")]
                if pd.isna(raw_artist) or artist_key(raw_artist) in known_artists:
                    continue
                artist = artist_key(raw_artist)
                genre = row[("track", "genre_top")]
                if add(f"fma:{track}", archive.read(name), ".mp3", "real", "FMA", artist,
                       None if pd.isna(genre) else str(genre), staging):
                    known_artists.add(artist)
                if len(rows) == 2 * positives:
                    break
    if len(rows) != 2 * positives:
        raise ValueError("Недостаточно независимых по исполнителю треков FMA")
    audit = {"revision": REVISION, "manifest_sha256": music.file_hash(folder / MANIFEST), "expected_fake": len(targets),
             "missing_fake": sorted(pending), "excluded": dict(skipped), "counts": dict(Counter(r["source"] for r in rows))}
    music.write_json(output / "sample.json", {"audit": audit, "recordings": rows})
    return rows, lambda row: np.load(output / row["path"], mmap_mode="r", allow_pickle=False), audit

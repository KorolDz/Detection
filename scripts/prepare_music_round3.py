"""Prepare a balanced v3 corpus while retaining the verified v2 audio split and features."""

import argparse
import csv
import json
import re
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from filelock import FileLock

from media_verify import music_tf as music
from media_verify.media import MediaError, decode_media
from media_verify.music_tf_evaluation import stable_sample
from media_verify.music_tf_external import artist_key
from media_verify.music_tf_training import fixed_key, pcm_hash, provenance, reencode, waveform, write_features
from scripts.download_music_round3 import DOWNLOADS, HUB, SONG_FILES, SONG_FOLDER
from scripts.download_music_tests import valid
from scripts.download_speech_benchmarks import matches_zenodo_file
from scripts.prepare_music_expansion import CLIP_SAMPLES, FIELDS, digest

PARENT_SOURCE = music.SOURCE.with_name("music-expanded-v2")
PARENT_ROOT = music.ROOT.with_name("music-tf-v2")
SOURCE = music.SOURCE.with_name("music-expanded-v3")
ROOT = music.ROOT.with_name("music-tf-v3")


def globaldisco_rows(downloads):
    spec = HUB["globaldisco"]
    folder = downloads / spec.folder
    index = music.read_json(folder / "download-manifest.json")
    files = index["files"]
    if (index["revision"] != spec.revision or index["repository"] != spec.repo or len(files) != spec.file_count
            or sum(info["bytes"] for info in files.values()) != spec.total_bytes):
        raise ValueError("Некорректный манифест GlobalDISCO")
    for name, info in sorted(files.items()):
        if not re.fullmatch(spec.file_pattern, name) or not valid(folder / name, info):
            raise ValueError(f"Контрольная сумма GlobalDISCO не совпала: {name}")
        if name.endswith(".parquet"):
            with pq.ParquetFile(folder / name) as parquet:
                for batch in parquet.iter_batches(batch_size=8, columns=["artist_id", "model", "audio"]):
                    for item in batch.to_pylist():
                        audio = item["audio"]
                        file = PurePosixPath(audio["path"]).name
                        yield {"track_id": f"globaldisco:{file}", "group": f"globaldisco:artist:{item['artist_id']}",
                               "source": f"GlobalDISCO:{item['model']}", "label": "fake"}, file, audio["bytes"]


def song_describer_rows(downloads, blocked_groups, blocked_artists, skipped):
    folder = downloads / SONG_FOLDER
    for name, info in SONG_FILES.items():
        if not matches_zenodo_file(folder / name, info["md5"], info["bytes"]):
            raise ValueError(f"Контрольная сумма Song Describer не совпала: {name}")
    with (folder / "audio_metadata.tsv").open(encoding="utf-8-sig", newline="") as stream:
        names = {int(row[0].split("_")[-1]): artist_key(row[4])
                 for row in csv.reader(stream, delimiter="\t") if len(row) >= 5 and row[0].startswith("track_")}
    with (folder / "song_describer.csv").open(encoding="utf-8-sig", newline="") as stream:
        tracks = {int(row["track_id"]): int(row["artist_id"]) for row in csv.DictReader(stream)}
    with zipfile.ZipFile(folder / "audio.zip") as archive:
        for member in sorted(archive.namelist()):
            match = re.fullmatch(r"audio/\d{2}/(\d+)\.2min\.mp3", member)
            if not match:
                continue
            key = int(match.group(1))
            if key not in tracks or not names.get(key):
                skipped["missing_track_or_artist"] += 1
                continue
            group = f"haim:artist_{tracks[key]:06d}"
            if group in blocked_groups or names[key] in blocked_artists:
                skipped["known_artist"] += 1
                continue
            yield {"track_id": f"jamendo:{key}", "group": group, "source": "SDD:MTG-Jamendo",
                   "label": "real"}, member, archive.read(member)


def split(group):
    return "validation" if digest(f"{music.SEED}/{group}")[0] < 48 else "train"


def stage(assets, source, directory, known_pcm, prefixes, known_ids, skipped):
    rows = []

    def read(asset):
        meta, name, data = asset
        if not data:
            return None
        temp = None
        if not isinstance(data, Path):
            with NamedTemporaryFile(dir=directory, suffix=Path(name).suffix.lower(), delete=False) as file:
                temp = Path(file.name)
                file.write(data)
        try:
            samples = decode_media(temp or data, sample_rate=music.RATE).samples
        except MediaError:
            return None
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        if len(samples) < music.WINDOW:
            return None
        size = min(len(samples), CLIP_SAMPLES)
        start = int.from_bytes(digest(f"{music.SEED}/{meta['track_id']}")[:8], "big") % (len(samples) - size + 1)
        clip = samples[start:start + size]
        if not any(features is not None for _, features in music.extract_track(clip)):
            return None
        int16 = np.clip(np.rint(clip * 32768), -32768, 32767).astype("<i2")
        return pcm_hash(samples), pcm_hash(samples[:music.WINDOW]), start, int16

    with ThreadPoolExecutor(max_workers=6) as pool:
        for number, batch in enumerate(batched(assets, 18), 1):
            for (meta, _, _), item in zip(batch, pool.map(read, batch), strict=True):
                if item is None:
                    skipped["decode_or_short_or_silent"] += 1
                    continue
                full, prefix, start, clip = item
                sha = pcm_hash(clip)
                if meta["track_id"] in known_ids or full in known_pcm or sha in known_pcm or prefix in prefixes:
                    skipped["repeat_id_or_pcm"] += 1
                    continue
                known_ids.add(meta["track_id"])
                known_pcm.update((full, sha))
                prefixes.add(prefix)
                relative = f"audio/{sha}.npy"
                write_features(source / relative, clip)
                rows.append({**meta, "domain": "music", "split": meta.get("split") or split(meta["group"]), "path": relative,
                             "sha256": sha, "original_pcm16_sha256": full, "start_sample": start,
                             "pcm16_sha256": sha, "duration_seconds": len(clip) / music.RATE})
            if number % 8 == 0:
                print(f"{batch[0][0]['label']} | подготовлено {len(rows)}", flush=True)
    return rows


def preserve_paths(rows):
    return [{**r, "path": r["path"] if r["path"].startswith("../") else f"../{PARENT_SOURCE.name}/{r['path']}"}
            for r in rows]


def add_features(rows, source, root, *, subset="round3"):
    """Balance new rows within each split and codec while keeping the parent's feature assignment."""
    added, excluded = [], []

    def features(row):
        samples = waveform(source, row)
        if row["split"] == "train":
            start = int.from_bytes(fixed_key(row)[:8], "big") % (len(samples) - music.WINDOW + 1)
            window = samples[start:start + music.WINDOW]
            clean = music.spectral_features(window)
            recoded = music.spectral_features(reencode(window, row["codec"])) if clean is not None else None
            parts = [clean, recoded] if clean is not None and recoded is not None else []
        else:
            parts = [part for _, part in music.extract_track(samples) if part is not None]
        location = f"features/{subset}/{row['pcm16_sha256']}.npy"
        write_features(root / location, np.asarray(parts, dtype=np.float16).reshape((-1, *music.SHAPE)))
        return {**row, "features": location, "windows": len(parts)}

    for role in ("train", "validation"):
        pools = [[r for r in rows if r["split"] == role and r["label"] == label] for label in ("real", "fake")]
        quota = min(map(len, pools))
        chosen = [r for bucket in pools for r in stable_sample(bucket, quota)]
        picked = {r["pcm16_sha256"] for r in chosen}
        excluded.extend({**r, "reason": f"{subset}_class_balance"} for bucket in pools for r in bucket
                        if r["pcm16_sha256"] not in picked)
        if role == "train":
            chosen = [{**r, "codec": i % 3} for i, r in enumerate(chosen)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            ready = list(pool.map(features, chosen))
        if role == "validation":
            added.extend(ready)
            continue
        for codec in range(3):
            buckets = [[r for r in ready if r["codec"] == codec and r["label"] == label and r["windows"] == 2]
                       for label in ("real", "fake")]
            balanced = min(map(len, buckets))
            added.extend(r for bucket in buckets for r in bucket[:balanced])
        trained = {r["pcm16_sha256"] for r in added}
        excluded.extend({**r, "reason": f"{subset}_silence_or_codec_balance"} for r in ready if r["pcm16_sha256"] not in trained)
        print(f"Новые признаки для {role}: {len(ready)}", flush=True)
    return added, excluded


def prepare(downloads=DOWNLOADS, source=SOURCE, root=ROOT):
    source.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "experiment.lock", timeout=0):
        prepared = root / "prepared.json"
        if prepared.is_file():
            existing = music.read_json(prepared)
            if existing["identity"] != provenance(source):
                raise ValueError("Изменился манифест v3")
            return existing["audit"]
        selection, _ = music.verify_bundle(PARENT_ROOT)
        previous_path = PARENT_ROOT / "prepared.json"
        previous = music.read_json(previous_path)
        if music.file_hash(previous_path) != selection["prepared_sha256"] or previous["identity"] != provenance(PARENT_SOURCE):
            raise ValueError("Манифест или происхождение признаков v2 не совпадают")
        old = previous["recordings"] + previous["excluded"]
        external = music.REPORTS / "external"
        holdout = music.read_json(external / "sample.json")["recordings"]
        known_pcm = {r[k] for r in old + holdout for k in ("pcm16_sha256", "original_pcm16_sha256") if r.get(k)}
        known_ids = {r["track_id"] for r in old + holdout if r.get("track_id")}
        groups = {r["group"] for r in old}
        artists = {artist_key(group.partition(":")[2]) for group in groups if group.startswith("archive-artist:")}
        artists.update(artist_key(r["group"]) for r in holdout if r["label"] == "real")
        prefixes = {pcm_hash(waveform(PARENT_SOURCE, r)[:music.WINDOW]) for r in previous["recordings"] if r["split"] == "test"}
        for r in holdout:
            samples = np.load(external / r["path"], mmap_mode="r", allow_pickle=False)
            prefixes.add(pcm_hash(samples[:music.WINDOW]))
        skipped = {"globaldisco": Counter(), "song_describer": Counter()}
        with TemporaryDirectory(dir=source) as temporary:
            temp = Path(temporary)
            real = stage(song_describer_rows(downloads, groups, artists, skipped["song_describer"]),
                         source, temp, known_pcm, prefixes, known_ids, skipped["song_describer"])
            fake = stage(globaldisco_rows(downloads), source, temp, known_pcm, prefixes, known_ids, skipped["globaldisco"])
        added, excluded = add_features(real + fake, source, root)
        if {r["split"] for r in added} != {"train", "validation"}:
            raise ValueError("В расширении отсутствуют пригодные новые данные для обучения или валидации")
        with (PARENT_SOURCE / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
            original = preserve_paths(list(csv.DictReader(file)))
        temp_manifest = source / "manifest.tmp"
        with temp_manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(original + real + fake)
        temp_manifest.replace(source / "manifest.csv")
        for row in previous["recordings"]:
            if "features" in row:
                relative = Path(row["features"])
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PARENT_ROOT / relative, target)
        recordings = preserve_paths(previous["recordings"]) + added
        audit = {"source_files": len(original + real + fake), "counts": dict(Counter(f"{r['split']}/{r['label']}" for r in recordings)),
                 "added": dict(Counter(f"{r['split']}/{r['source']}" for r in added)), "skipped_import": skipped,
                 "excluded_after_import": dict(Counter(r["reason"] for r in excluded)),
                 "parent_prepared_sha256": selection["prepared_sha256"]}
        music.write_json(prepared, {"identity": provenance(source), "audit": audit, "recordings": recordings,
                                    "excluded": preserve_paths(previous["excluded"]) + excluded})
        return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    args = parser.parse_args()
    print(json.dumps(prepare(args.downloads), ensure_ascii=False, indent=2))

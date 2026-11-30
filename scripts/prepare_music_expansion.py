"""Stage the second music-training corpus from verified local downloads."""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import unicodedata
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from media_verify import music_tf as music
from media_verify.media import MediaError, decode_media
from media_verify.music_tf_external import artist_key
from media_verify.music_tf_training import pcm_hash, waveform, write_features
from scripts.download_music_expansion import DATASETS, DOWNLOADS

SOURCE = music.SOURCE.with_name("music-expanded-v2")
FIELDS = ("path", "domain", "label", "split", "group", "source", "sha256", "track_id", "original_pcm16_sha256", "start_sample")
CLIP_SAMPLES = 30 * music.RATE
UDIO_LIMIT = 1100


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


@dataclass(frozen=True)
class Track:
    key: str
    group: str
    source: str
    path: Path
    offset: int = 0
    size: int = 0
    member: str = ""

    @property
    def split(self):
        return "validation" if digest(f"{music.SEED}/{self.group}")[0] < 32 else "train"


def title_key(value):
    folded = unicodedata.normalize("NFKC", value).casefold().strip()
    title = re.split(r"\s+ext\b|\s+\(?remix\b", folded, maxsplit=1)[0]
    return " ".join(re.findall(r"\w+", title))


def verify_source(downloads, key):
    dataset = DATASETS[key]
    folder = downloads / dataset.folder
    info = music.read_json(folder / "download-manifest.json")
    if info["repository"] != dataset.repo or info["revision"] != dataset.revision:
        raise ValueError(f"Неверная ревизия {dataset.folder}")
    if len(info["files"]) != dataset.file_count or sum(x["bytes"] for x in info["files"].values()) != dataset.total_bytes:
        raise ValueError(f"Неполный манифест {dataset.folder}")
    for name, entry in info["files"].items():
        if not re.fullmatch(dataset.file_pattern, name) or (folder / name).stat().st_size != entry["bytes"]:
            raise ValueError(f"Не совпала запись загрузки {dataset.folder}/{name}")
    return folder, info


def suno_tracks(folder):
    with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            relative = row["file_name"]
            if row["status"] != "complete" or not re.fullmatch(r"audio/[^/]+\.mp3", relative):
                continue
            style = row["gpt_description_prompt"].strip().casefold()
            lyrics = row["prompt_letras"].strip().casefold()
            token = digest(style + "\n" + lyrics).hex() if style or lyrics else title_key(row["title"])
            yield Track(row["id"], f"suno:{token or row['id']}",
                        f"Kukedlc:Suno-{row['major_model_version']}", folder / relative)


def udio_tracks(folder, plan):
    for name in sorted(plan["files"]):
        if not name.endswith(".tar"):
            continue
        path = folder / name
        with tarfile.open(path, "r:") as archive:
            members = {item.name: item for item in archive if item.isfile()}
            for key, info in members.items():
                if not key.endswith(".json"):
                    continue
                audio = members.get(key[:-5] + ".mp3")
                if audio is None:
                    continue
                with archive.extractfile(info) as source:
                    row = json.load(source)
                token = title_key(row["title"])
                yield Track(row["id"], f"udio:{token or row['id']}", "Blanchon:Udio",
                            path, offset=audio.offset_data, size=audio.size)


def fma_tracks(parent, archive, blocked_artists):
    with zipfile.ZipFile(parent / "fma_metadata.zip") as metadata:
        with metadata.open("fma_metadata/tracks.csv") as raw:
            lines = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            fields = list(zip(next(lines), next(lines)))
            artist_index = fields.index(("artist", "name"))
            next(lines)
            artists = {int(row[0]): artist_key(row[artist_index]) for row in lines if row[0].isdigit()}
    for name in archive.namelist():
        if not re.search(r"(?:^|/)\d{6}\.mp3$", name):
            continue
        key = Path(name).stem
        artist = artists.get(int(key))
        if artist and artist not in blocked_artists:
            yield Track(f"fma:{key}", f"archive-artist:{artist}", "FMA", Path(archive.filename), member=name)


def holdout(base, external):
    pool = music.read_json(music.ROOT / "prepared.json")
    external_rows = music.read_json(external / "sample.json")["recordings"]
    local = pool["recordings"] + pool["excluded"]
    artists = {artist_key(r["group"].partition(":")[2]) for r in local if r["group"].startswith("archive-artist:")}
    artists.update(artist_key(r["group"]) for r in external_rows if r["label"] == "real")
    hashes = {r["pcm16_sha256"] for r in local + external_rows}
    ids = {r[key] for r in local + external_rows for key in ("track_id", "original_id") if r.get(key)}
    prefixes = set()
    for item in local:
        if item["split"] in {"validation", "test"}:
            prefixes.add(pcm_hash(waveform(base, item)[:music.WINDOW]))
    for item in external_rows:
        samples = np.load(external / item["path"], mmap_mode="r", allow_pickle=False)
        prefixes.add(pcm_hash(samples[:music.WINDOW]))
    return artists, hashes, ids, prefixes


def read_track(track, archive, temp):
    if not (track.member or track.size):
        return decode_media(track.path, sample_rate=music.RATE).samples
    temporary_id = digest(f"{track.path}/{track.offset}/{track.member}").hex()
    path = temp / f"{temporary_id}.mp3"
    if track.member:
        raw = archive.read(track.member)
    else:
        with track.path.open("rb") as source:
            source.seek(track.offset)
            raw = source.read(track.size)
    try:
        path.write_bytes(raw)
        return decode_media(path, sample_rate=music.RATE).samples
    finally:
        path.unlink(missing_ok=True)


def crop(samples, track, label):
    data = samples[:CLIP_SAMPLES]
    start = 0
    if label == "fake" and len(samples) > CLIP_SAMPLES:
        start = int.from_bytes(digest(f"{music.SEED}/{track.key}")[:8], "big") % (len(samples) - CLIP_SAMPLES + 1)
        data = samples[start:start + CLIP_SAMPLES]
    if len(data) < music.WINDOW or not any(features is not None for _, features in music.extract_track(data)):
        return None
    return np.clip(np.rint(data * 32768), -32768, 32767).astype("<i2"), start


def stage(catalog, label, output, temp, seen, quota=None, archive=None, one_per_group=False):
    hashes, prefixes, known_ids = seen
    counts, skipped = Counter(), Counter()
    accepted, groups = [], set()
    ordered = sorted(catalog, key=lambda track: digest(f"{music.SEED}/{track.key}"))
    limit = sum(quota.values()) if quota else len(ordered)

    def decode(track):
        try:
            samples = read_track(track, archive, temp)
        except MediaError:
            return None
        return pcm_hash(samples), pcm_hash(samples[:music.WINDOW]), crop(samples, track, label)

    with ThreadPoolExecutor(max_workers=6) as workers:
        for index in range(0, len(ordered), 36):
            batch = [r for r in ordered[index:index + 36] if (quota is None or counts[r.split] < quota[r.split])
                     and (not one_per_group or r.group not in groups) and r.key not in known_ids]
            for track, item in zip(batch, workers.map(decode, batch), strict=True):
                if track.key in known_ids or (one_per_group and track.group in groups):
                    skipped["repeated_group_or_id"] += 1
                    continue
                if quota is not None and counts[track.split] >= quota[track.split]:
                    continue
                if item is None or item[2] is None:
                    skipped["decode_or_short_or_silent"] += 1
                    continue
                full, prefix, (clip, start) = item
                sha = pcm_hash(clip)
                if full in hashes or sha in hashes or prefix in prefixes:
                    skipped["duplicate_pcm"] += 1
                    continue
                hashes.update((sha, full))
                prefixes.add(prefix)
                known_ids.add(track.key)
                groups.add(track.group)
                counts[track.split] += 1
                relative = f"audio/{sha}.npy"
                write_features(output / relative, clip)
                accepted.append({"path": relative, "domain": "music", "label": label, "split": track.split,
                                 "group": track.group, "source": track.source, "sha256": sha,
                                 "track_id": track.key, "original_pcm16_sha256": full, "start_sample": start})
            if (index // 36) % 6 == 5 or len(accepted) >= limit:
                print(f"{label} {ordered[0].source}: {len(accepted)}, проверено до {min(index+36, len(ordered))}", flush=True)
            if len(accepted) >= limit:
                break
    return accepted, dict(skipped)


def prepare(downloads, fma, output):
    base = music.SOURCE
    external = music.REPORTS / "external"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "staging.lock", timeout=0):
        ready = output / "sources.json"
        if ready.is_file():
            info = music.read_json(ready)
            if music.file_hash(output / "manifest.csv") != info["manifest_sha256"]:
                raise ValueError("Изменился манифест расширения")
            return info
        suno, suno_index = verify_source(downloads, "suno")
        udio, udio_index = verify_source(downloads, "udio")
        artists, hashes, ids, prefixes = holdout(base, external)
        print(f"Защищено {len(hashes)} известных PCM и {len(artists)} групп исполнителей", flush=True)
        seen = hashes, prefixes, ids
        with TemporaryDirectory(dir=output) as tmp, zipfile.ZipFile(fma / "fma_small.zip") as archive:
            temp = Path(tmp)
            suno_rows, suno_skip = stage(list(suno_tracks(suno)), "fake", output, temp, seen, one_per_group=True)
            udio_rows, udio_skip = stage(list(udio_tracks(udio, udio_index)), "fake", output, temp, seen,
                                        Counter(train=UDIO_LIMIT, validation=160), one_per_group=True)
            fake_rows = suno_rows + udio_rows
            counts = Counter(r["split"] for r in fake_rows)
            if not suno_rows or not udio_rows or min(counts["train"], counts["validation"]) < 1:
                raise ValueError("Недостаточно новых записей для обучения и валидации")
            real_rows, real_skip = stage(list(fma_tracks(fma, archive, artists)), "real", output, temp, seen,
                                        counts, archive=archive)
            if Counter(r["split"] for r in real_rows) != counts:
                raise ValueError(f"Недостаточно независимых треков FMA: {Counter(r['split'] for r in real_rows)} из {counts}")
        new_rows = fake_rows + real_rows
        with (base / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            original = list(csv.DictReader(stream))
        for row in original:
            if not row["path"].startswith("../"):
                row["path"] = f"../{base.name}/{row['path']}"
        manifest = output / "manifest.csv"
        temp_manifest = manifest.with_suffix(".tmp")
        with temp_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(original + new_rows)
        temp_manifest.replace(manifest)
        result = {"manifest_sha256": music.file_hash(manifest), "base_sha256": music.file_hash(base / "manifest.csv"),
                  "original_tracks": len(original), "clip_seconds": CLIP_SAMPLES / music.RATE,
                  "artifactbench_holdout_sha256": music.file_hash(external / "sample.json"),
                  "revisions": {"suno": suno_index["revision"], "udio": udio_index["revision"]},
                  "new_tracks": dict(Counter(f"{x['split']}/{x['label']}/{x['source']}" for x in new_rows)),
                  "exclusions": {"suno": suno_skip, "udio": udio_skip, "fma": real_skip}}
        music.write_json(ready, result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    parser.add_argument("--fma", type=Path, default=music.PROJECT_ROOT.parent)
    parser.add_argument("--output", type=Path, default=SOURCE)
    args = parser.parse_args()
    print(json.dumps(prepare(args.downloads, args.fma, args.output), ensure_ascii=False, indent=2))
